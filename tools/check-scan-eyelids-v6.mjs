import {build} from 'esbuild'
import {chromium} from 'playwright-core'
import fs from 'node:fs/promises'
import path from 'node:path'
import {spawnSync} from 'node:child_process'
import {createPhysiology} from '../web/ocular/physiology.js'

const output=path.resolve('.cache/scan-eyelids-v6'),motion=process.argv.includes('--motion'),diagnose=process.argv.includes('--diagnose')
await fs.mkdir(output,{recursive:true})
const wrapper=`
import './web/head-study.js';
import * as T from 'three';
import {attachScanEyelidsV6} from './web/ocular/scan-eyelids-v6.js';
const lab=window.headStudy;
if(lab.settings.identity!=='fitted')await lab.loadIdentity('fitted');
await lab.view('reference');
const rig=await attachScanEyelidsV6(T,lab.model);
rig.lidNormals.chain(lab.model.getObjectByName('Head').material);
const rendered=lab.renderer,cam=lab.camera,gl=rendered.getContext();
function camera(view){
 const pair=view==='pair',angle=view==='side'?30*Math.PI/180:0;
 const target=new T.Vector3(pair?0:29.1,1.15,14.4),distance=pair?174:66;
 cam.clearViewOffset();cam.aspect=rendered.domElement.clientWidth/rendered.domElement.clientHeight;cam.fov=28;
 cam.position.set(target.x+distance*Math.sin(angle),target.y+2.1,target.z+distance*Math.cos(angle));
 cam.lookAt(target);cam.updateProjectionMatrix();cam.updateMatrixWorld();
}
function frame(p){camera(p.view??'front');rig.setPose(p);lab.render();return {states:rig.getStats().states,error:gl.getError()}}
function opticalDifference(p){
 frame(p);
 const get=()=>{const bytes=new Uint8Array(gl.drawingBufferWidth*gl.drawingBufferHeight*4);gl.readPixels(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight,gl.RGBA,gl.UNSIGNED_BYTE,bytes);return bytes};
 const before=get(),objects=[];
 lab.model.traverse(o=>{if(o.isMesh&&/^Lens|^Realtime/.test(o.name)){objects.push([o,o.visible]);o.visible=false}});
 lab.render();const after=get();for(const [o,was] of objects)o.visible=was;lab.render();
 let max=0,n=0,above30=0;
 for(let i=0;i<before.length;i+=4){const delta=Math.max(...[0,1,2].map(c=>Math.abs(before[i+c]-after[i+c])));max=Math.max(max,delta);if(delta>=8)n++;if(delta>=30)above30++}
 return {pixelsDelta8:n,pixelsDelta30:above30,maximum:max,dimensions:[gl.drawingBufferWidth,gl.drawingBufferHeight]}
}
const surface=lab.model.getObjectByName('Head'),original=surface.material,normalMap=original.normalMap;
const flat=new T.MeshStandardMaterial({color:'#999999',roughness:.78});
const albedo=new T.MeshBasicMaterial({map:original.map});
const fadeMask=new T.ShaderMaterial({vertexShader:'attribute vec2 scanLidFoldMask;varying float v;void main(){v=scanLidFoldMask.x;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'varying float v;void main(){gl_FragColor=vec4(vec3(v),1.);}'});
function diagnostic(kind) {
 surface.material=kind==='clay'?flat:kind==='albedo'?albedo:kind==='fold-mask'?fadeMask:original;
 rig.lidNormals.setBlink(kind==='unfold-off'?0:1,kind==='unfold-off'?0:1);
 const shaft=lab.model.getObjectByName('Lashes'),lash=shaft.material;
 shaft.renderOrder=kind==='lash-xray'?100:0;lash.depthTest=kind!=='lash-xray';
 const wanted=kind==='front-culling'?T.FrontSide:T.DoubleSide;if(lash.side!==wanted){lash.side=wanted;lash.needsUpdate=true}
 const n=kind==='no-normal'?null:normalMap;if(original.normalMap!==n){original.normalMap=n;original.needsUpdate=true}
 lab.model.traverse(o=>{const name=o.name.replaceAll('_',' ');if(name==='Eye Wet')o.visible=kind!=='no-wet';if(name==='Lashes')o.visible=kind!=='no-lashes'});
 lab.render();
}
window.scanEyeQA={frame,opticalDifference,diagnostic,rig,lab,ready:true};`
const bundle=(await build({stdin:{contents:wrapper,resolveDir:process.cwd()},format:'esm',target:'es2022',bundle:true,write:false})).outputFiles[0].contents
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME??'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=d3d11']})
try{
 const errors=[],page=await browser.newPage({viewport:{width:940,height:650},deviceScaleFactor:1})
 page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(['warning','error'].includes(m.type()))errors.push(m.text())})
 await page.route('**/web/head-study.bundle.js',r=>r.fulfill({body:Buffer.from(bundle),contentType:'text/javascript'}))
 await page.goto('http://127.0.0.1:8766/?identity=fitted',{waitUntil:'load'})
 await page.waitForFunction(()=>window.scanEyeQA?.ready,null,{timeout:90000})
 await page.addStyleTag({content:'header,aside,nav,.caption{display:none!important}main{display:block!important}#stage{width:940px!important;height:650px!important;min-height:650px!important}'})
 await page.waitForFunction(()=>window.headStudy.renderer.domElement.width===940)
 const shots=[['front-open','front',0],['front-half','front',.5],['front-closed','front',1],
  ['side-open','side',0],['side-half','side',.5],['side-closed','side',1],['pair-open','pair',0],['pair-closed','pair',1]]
 for(const [name,view,b] of shots){
  const r=await page.evaluate(p=>window.scanEyeQA.frame(p),{view,blink:b});if(r.error)throw Error('GL '+r.error)
  await page.locator('canvas').screenshot({path:path.join(output,name+'.png')})
 }
 await page.evaluate(()=>window.scanEyeQA.frame({view:'pair',blinkLeft:1,blinkRight:0}));
 await page.locator('canvas').screenshot({path:path.join(output,'pair-wink.png')})
 if(diagnose){
  await page.evaluate(()=>window.scanEyeQA.frame({view:'front',blink:1}))
  for(const kind of ['beauty','unfold-off','fold-mask','albedo','no-normal','no-wet','no-lashes','lash-xray','clay','front-culling']){
   await page.evaluate(k=>window.scanEyeQA.diagnostic(k),kind)
   await page.locator('canvas').screenshot({path:path.join(output,'closed-'+kind+'.png')})
  }
  await page.evaluate(()=>window.scanEyeQA.diagnostic('beauty'))
 }
 const tests=[]
 for(const [view,b,yaw,pitch] of [['front',0,0,0],['front',1,0,0],['side',1,0,0],['front',1,.5,.32],['side',1,-.48,-.3],['pair',1,.4,-.32]]){
  const pose={view,blink:b,gazeYaw:yaw,gazePitch:pitch}
  const result=await page.evaluate(p=>window.scanEyeQA.opticalDifference(p),pose)
  tests.push({pose,...result})
 }
 let trace=[]
 if(motion){
  const phys=createPhysiology({seed:672,fixation:false}),samples=[]
  for(let i=0;i<7000;i++){const p=phys.step(1/60,{target:[0,0,650],luminance:64});samples.push({time:p.time,blink:p.blink,gazeYaw:p.yaw,gazePitch:p.pitch})
   if(i>50&&p.blink===0&&samples.slice(-22).some(x=>x.blink>=.999)){trace=samples.slice(-40);break}}
  if(!trace.length)throw Error('No natural blink')
  const frames=path.join(output,'motion');await fs.mkdir(frames,{recursive:true})
  for(const [i,p] of trace.entries()){
   await page.evaluate(p=>window.scanEyeQA.frame(p),{view:'pair',...p})
   await page.locator('canvas').screenshot({path:path.join(frames,String(i).padStart(3,'0')+'.png')})
  }
  const ff=spawnSync(process.env.EYELID_FFMPEG??'F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe',
   ['-hide_banner','-loglevel','error','-y','-framerate','60','-i',path.join(frames,'%03d.png'),'-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',path.join(output,'natural-blink.mp4')],{encoding:'utf8'})
  if(ff.error||ff.status!==0)throw Error(ff.error?.message??ff.stderr)
 }
 const report={scope:'Native scan PBR, perspective camera. GPU difference hides only the supplied lenses and optical spheres.',tests,trace,errors}
 await fs.writeFile(path.join(output,motion?'gpu-motion.json':'gpu-still.json'),JSON.stringify(report,null,2))
 console.log(JSON.stringify({tests,frames:trace.length,errors}))
 if(errors.length)process.exitCode=1
}finally{await browser.close()}
