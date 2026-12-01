// Greybox review. All meshes share the same material, lamps, orthographic
// viewing volume and sampling. A local, temporary HTTP server closes on exit.
import fs from 'node:fs/promises'
import http from 'node:http'
import path from 'node:path'
import {build} from 'esbuild'
import {chromium} from 'playwright-core'

const dir=path.resolve(process.argv[2]??'.cache/eyelid-v4')
const diagnostic=process.argv.includes('--diagnostics')
const names=diagnostic?['source-unmodified-triangles','registration-zero-relief','diagnostic-unmasked']:
  ['target-v3','donor-aligned','retargeted-closed']
const source=`
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const rw=680,rh=484;
const out=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
out.setSize(rw,rh,false);out.shadowMap.enabled=true;out.shadowMap.type=T.PCFSoftShadowMap;
out.outputColorSpace=T.SRGBColorSpace;document.body.appendChild(out.domElement);
const scene=new T.Scene();scene.background=new T.Color('#2c3034');
const camera=new T.OrthographicCamera(-19.7,19.7,14.02,-14.02,.1,210);
const matte=new T.MeshStandardMaterial({color:0xa2a2a2,roughness:.86,metalness:0});
const key=new T.DirectionalLight('#ffffff',2.30),hemi=new T.HemisphereLight('#edf1f2','#b3a7a2',.36);
key.castShadow=true;key.shadow.mapSize.set(2048,2048);
Object.assign(key.shadow.camera,{left:-37,right:37,top:33,bottom:-33,near:.5,far:140});
key.shadow.normalBias=.023;key.shadow.bias=-.000028;
scene.add(hemi,key,key.target);
const subjects=[];
for(const file of ${JSON.stringify(names)}){
 const g=(await new GLTFLoader().loadAsync('/'+file+'.glb')).scene;g.scale.setScalar(1000);
 g.traverse(o=>{if(o.isMesh){o.material=matte;o.castShadow=o.receiveShadow=true;}});
 scene.add(g);g.visible=false;subjects.push(g);
}
const buffer=()=>{const g=out.getContext();const p=new Uint8Array(rw*rh*4);g.readPixels(0,0,rw,rh,g.RGBA,g.UNSIGNED_BYTE,p);return p;};
window.show=(index,view,shadowEnabled=true)=>{
 for(let i=0;i<subjects.length;i++)subjects[i].visible=i===index;
 const settings={front:[[0,1.,85],[-30,28,53]],oblique:[[32,9,68],[-12,24,51]],raking:[[0,1,85],[55,21,16]]}[view];
 camera.position.fromArray(settings[0]);camera.lookAt(0,1,9.5);camera.updateMatrixWorld();
 key.position.fromArray(settings[1]);key.target.position.set(0,.2,10);key.target.updateMatrixWorld();
 const active=subjects[index],cast=value=>active.traverse(o=>{if(o.isMesh)o.castShadow=value;});
 cast(false);out.render(scene,camera);const raw=buffer();
 cast(true);out.render(scene,camera);const shadow=buffer();
 if(!shadowEnabled){cast(false);out.render(scene,camera);}
 let affected=0,area=0,sum=0,peak=0;
 for(let y=130;y<386;y++)for(let x=72;x<606;x++){const i=(y*rw+x)*4;
  const d=raw[i]-shadow[i];area++;if(d>=4){affected++;sum+=d;peak=Math.max(peak,d);}}
 return {roiPixels:area,shadowedPixelsAbove3:affected,meanDropOnChanged:affected?sum/affected:0,peakDrop:peak,glError:out.getContext().getError()};
};
window.ready=true;`
const js=(await build({stdin:{contents:source,resolveDir:process.cwd()},bundle:true,format:'esm',
  target:'es2022',write:false})).outputFiles[0].contents
const server=http.createServer(async(req,res)=>{
  try{
    if(req.url==='/'){res.setHeader('content-type','text/html');res.end('<body style="margin:0"><script type="module" src="/render.js"></script></body>');return}
    if(req.url==='/render.js'){res.setHeader('content-type','text/javascript');res.end(js);return}
    if(names.some(n=>req.url==='/'+n+'.glb')){res.setHeader('content-type','model/gltf-binary');res.end(await fs.readFile(path.join(dir,req.url.slice(1))));return}
    res.writeHead(404);res.end()
  }catch(err){res.writeHead(500);res.end(String(err))}
})
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
let browser
try{
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH??'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=d3d11']})
 const page=await browser.newPage({viewport:{width:680,height:484}});page.on('pageerror',e=>console.error(e.message))
 await page.goto('http://127.0.0.1:'+server.address().port)
 await page.waitForFunction(()=>window.ready,null,{timeout:60000})
 const report={}
 for(const [i,name] of names.entries()){
   report[name]={}
   for(const view of ['front','oblique','raking']){
     const stats=await page.evaluate(([i,v])=>window.show(i,v),[i,view])
     if(stats.glError)throw Error('WebGL error '+stats.glError)
     report[name][view]=stats
     await page.locator('canvas').screenshot({path:path.join(dir,name+'-'+view+'.png')})
     if(diagnostic&&view==='front'){
       await page.evaluate(i=>window.show(i,'front',false),i)
       await page.locator('canvas').screenshot({path:path.join(dir,name+'-front-no-shadow.png')})
     }
   }
 }
 await fs.writeFile(path.join(dir,diagnostic?'diagnostic-shadow-check.json':'grey-shadow-check.json'),JSON.stringify(report,null,2))
 console.log(JSON.stringify(report,null,2))
}finally{await browser?.close();server.close()}
