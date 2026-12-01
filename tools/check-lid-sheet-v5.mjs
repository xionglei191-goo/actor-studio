import fs from 'node:fs/promises'
import path from 'node:path'
import http from 'node:http'
import {spawnSync} from 'node:child_process'
import {build} from 'esbuild'
import {chromium} from 'playwright-core'
import {createPhysiology} from '../web/ocular/physiology.js'
import {requireWritableEyelidOutput} from './eyelid-archive.mjs'

const dest=path.resolve(process.argv[2]??'.cache/eyelid-v5')
requireWritableEyelidOutput(process.cwd(),dest)
await fs.mkdir(dest,{recursive:true})
const source=`
import * as T from 'three';
import {createAnatomy} from './web/ocular/anatomy.js';
import {createLidSheetCandidate} from './web/ocular/lid-sheet-v5.js';
const W=640,H=416;
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setSize(W,H,false); renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color('#3e4244');
const camera=new T.OrthographicCamera(-20,20,13,-13,.1,210);
const hemi=new T.HemisphereLight(0xffffff,0xada9a8,1.04);
const light=new T.DirectionalLight(0xffffff,2.1);light.position.set(-31,30,58);light.target.position.set(0,1,8);
light.castShadow=true;light.shadow.mapSize.set(2048,2048);
Object.assign(light.shadow.camera,{left:-36,right:36,top:31,bottom:-31,near:.5,far:160});
light.shadow.bias=-.00004;light.shadow.normalBias=.024;
const fill=new T.DirectionalLight(0xffffff,.31);fill.position.set(30,4,51);
scene.add(hemi,light,light.target,fill);
const a=createAnatomy(T,{seed:9217,side:'left'});scene.add(a.group);
const skin=new T.MeshStandardMaterial({color:0x999999,roughness:.79,metalness:0});
const lining=new T.MeshStandardMaterial({color:0xb2b2b2,roughness:.55,vertexColors:true,transparent:true});
const white=new T.MeshStandardMaterial({color:0xadadad,roughness:.62});
a.group.traverse(obj=>{if(!obj.isMesh)return;if(/cilia|brow guard|lash|hair|meniscus/i.test(obj.name)){
 obj.visible=false;return;}
 if(/canthus|conjunctiva/i.test(obj.name)){const c=obj.geometry.attributes.color;
   for(let i=0;i<c.count;i++){const k=.24*c.getX(i)+.65*c.getY(i)+.11*c.getZ(i);c.setXYZ(i,k,k,k);}c.needsUpdate=true;}
 obj.material=obj===a.sclera?white:/eyelid,|margin/i.test(obj.name)?skin:lining;
 obj.castShadow=true;obj.receiveShadow=true;});
const pts=[],cols=[],ix=[],rings=32,sectors=96,rc=7.8;
for(let j=0;j<=rings;j++)for(let i=0;i<=sectors;i++){
 const r=5.8*j/rings,t=2*Math.PI*i/sectors,z=12.943707506224468-r*r/(rc*(1+Math.sqrt(1-.74*r*r/rc**2)));
 pts.push(r*Math.cos(t),r*Math.sin(t),z);const c=r<1.75?.047:.18+.05*Math.sin(Math.PI*r/5.8);
 cols.push(c,c,c);if(j<rings&&i<sectors){const k=j*(sectors+1)+i,n=k+sectors+1;ix.push(k,n,k+1,k+1,n,n+1);}
}
const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pts,3));
g.setAttribute('color',new T.Float32BufferAttribute(cols,3));g.setIndex(ix);g.computeVertexNormals();
const cap=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness:.40,side:T.DoubleSide}));a.globe.add(cap);
const candidate=createLidSheetCandidate(T,a),orig=candidate.sourceGeometry;
window.show=({mode,blink,yaw=0,pitch=0,angle=0})=>{
 const p={blink,gazeYaw:yaw,gazePitch:pitch};a.setPose(p);a.globe.rotation.set(-pitch,yaw,0,'YXZ');
 candidate.update(p);candidate.mesh.geometry=mode==='v5'?candidate.geometry:orig;
 const t=angle*Math.PI/180;camera.position.set(77*Math.sin(t),2,9+77*Math.cos(t));camera.lookAt(0,2,9);camera.updateMatrixWorld();
 renderer.render(scene,camera);return {stats:candidate.getStats(),glError:renderer.getContext().getError()};
};
window.ready=true;`
const bytes=(await build({stdin:{contents:source,resolveDir:process.cwd()},bundle:true,format:'esm',target:'es2022',write:false})).outputFiles[0].contents
const server=http.createServer((req,res)=>{
  if(req.url==='/eye.js'){res.setHeader('content-type','text/javascript');res.end(bytes)}
  else{res.setHeader('content-type','text/html');res.end('<body style="margin:0"><script type="module" src="/eye.js"></script>')}
})
await new Promise(ok=>server.listen(0,'127.0.0.1',ok))
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH??'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=d3d11']})
try{
  const page=await browser.newPage({viewport:{width:640,height:416}}),errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.goto('http://127.0.0.1:'+server.address().port);await page.waitForFunction(()=>window.ready,null,{timeout:60000})
  const stats=[]
  for(const mode of ['base','v5'])for(const angle of [0,30])for(const [name,blink] of [['open',0],['half',.5],['closed',1]]){
    const r=await page.evaluate(opts=>window.show(opts),{mode,angle,blink});if(r.glError)throw Error('WebGL error '+r.glError)
    await page.locator('canvas').screenshot({path:path.join(dest,mode+'-'+angle+'-'+name+'.png')})
    if(mode==='v5'&&angle===0)stats.push(r.stats)
  }
  const model=createPhysiology({seed:672,fixation:false}),frames=[],history=[]
  for(let i=0;i<7200;i++){
    const s=model.step(1/60,{target:[0,0,650],luminance:64})
    history.push({t:s.time,blink:s.blink,yaw:s.yaw,pitch:s.pitch})
    if(i>50&&s.blink===0&&history.slice(-22).some(p=>p.blink>=.999)){
      frames.push(...history.slice(-40));break
    }
  }
  if(!frames.length)throw Error('No full natural blink found')
  const movie=path.join(dest,'motion');await fs.mkdir(movie,{recursive:true})
  for(const [i,f] of frames.entries()){
    for(const mode of ['base','v5']){
      const r=await page.evaluate(opts=>window.show(opts),{mode,angle:30,...f})
      if(r.glError)throw Error('WebGL error '+r.glError)
      const filename=(mode==='base'?'base-':'')+String(i).padStart(3,'0')+'.png'
      await page.locator('canvas').screenshot({path:path.join(movie,filename)})
    }
  }
  const ffmpeg=process.env.EYELID_FFMPEG??'F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe'
  const ff=spawnSync(ffmpeg,['-hide_banner','-loglevel','error','-y','-framerate','60','-i',path.join(movie,'%03d.png'),
    '-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',path.join(dest,'natural-blink-60fps.mp4')],{encoding:'utf8'})
  if(ff.error||ff.status!==0)throw Error(ff.error?.message??ff.stderr)
  const compare=spawnSync(ffmpeg,['-hide_banner','-loglevel','error','-y','-framerate','60','-i',path.join(movie,'base-%03d.png'),
    '-framerate','60','-i',path.join(movie,'%03d.png'),'-filter_complex','[0:v][1:v]hstack=inputs=2','-an',
    '-c:v','libx264','-crf','16','-pix_fmt','yuv420p',path.join(dest,'natural-blink-comparison.mp4')],{encoding:'utf8'})
  if(compare.error||compare.status!==0)throw Error(compare.error?.message??compare.stderr)
  await fs.writeFile(path.join(dest,'motion-check.json'),JSON.stringify({errors,states:stats,dtSeconds:1/60,naturalBlink:frames},null,2))
  console.log(JSON.stringify({states:stats,checkedRenders:12,motionFrames:frames.length,errors}))
  if(errors.length)process.exitCode=1
}finally{await browser.close();server.close()}
