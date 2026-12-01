import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {mkdir,readFile,writeFile} from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {chromium} from 'playwright-core'
import sharp from 'sharp'

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const runtime=path.join(root,'assets/private/ten24-head/runtime')
const output=path.join(root,'evidence/identity-depth-v7')
const url=process.env.PRIVATE_HEAD_URL||'http://127.0.0.1:8766/'
const driver=process.env.DEPTH_ANGLE||'swiftshader'
const sha=bytes=>createHash('sha256').update(bytes).digest('hex')
await mkdir(output,{recursive:true})
const headMeta=JSON.parse(await readFile(path.join(runtime,'v7/identity-depth.json'),'utf8'))
const hair=await readFile(path.join(runtime,'v6/identity-hair.glb'))
const evidence={renderer:driver,url,hairSHA256:sha(hair),shots:{},materials:{},resources:{},errors:{},colors:{}}
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:[`--use-angle=${driver}`,...(driver==='swiftshader'?['--enable-unsafe-swiftshader']:[])]})
try{
 for(const variant of ['baseline','candidate']){
  const glb=await readFile(path.join(runtime,variant==='baseline'?'identity-fitted-head.glb':'v7/identity-depth-candidate.glb'))
  assert.equal(sha(glb),variant==='baseline'?headMeta.sourceGLBSHA256:headMeta.candidateSHA256)
  const context=await browser.newContext({viewport:{width:1400,height:1000},deviceScaleFactor:1}),page=await context.newPage()
  const errors=[],requests={}
  page.on('pageerror',error=>errors.push(String(error)));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
  const resourceNames=new Set()
  page.on('response',response=>{const key=new URL(response.url()).pathname;if(key.includes('/assets/')||key.includes('.bundle.js'))resourceNames.add(key)})
  for(const [key,contents] of [['/assets/runtime/identity-hair.glb',hair],['/assets/runtime/identity-fitted-head.glb',glb]]){
   await page.route('**'+key,async route=>{requests[key]=sha(contents);await route.fulfill({status:200,body:contents,contentType:'model/gltf-binary'})})
  }
  await page.goto(url+'?identity=fitted&view=reference',{waitUntil:'networkidle',timeout:120000})
  await page.waitForFunction(()=>window.headStudy?.ready&&window.headStudy?.hair,null,{timeout:120000})
  evidence.materials[variant]=await page.evaluate(async()=>{
   const s=window.headStudy;await s.set({angle:-38,exposure:1,diffusion:true,normal:true,identityColor:true,hair:true})
   s.hair.traverse(o=>{if(o.isMesh&&o.material.userData.castShadow===false)o.castShadow=false})
   const result={};s.model.traverse(o=>{if(o.isMesh){const m=o.material;result[o.name]={name:m.name,color:m.color?.toArray(),roughness:m.roughness,metalness:m.metalness,map:m.map?.source.data.currentSrc,normal:m.normalMap?.source.data.currentSrc}}});return result
  })
  for(const view of ['reference','side','profile']){
   const camera=await page.evaluate(async view=>{
    const s=window.headStudy;await s.view(view==='profile'?'side':view)
    if(view==='profile'){
     s.settings.view='reference';s.camera.position.set(770*Math.sin(68*Math.PI/180),4,770*Math.cos(68*Math.PI/180)-62);s.camera.lookAt(0,-25,-62);s.camera.updateMatrixWorld()
    }
    s.render();const c=s.cameraData(),gl=s.renderer.getContext();return{width:c.width,height:c.height,projection:c.projectionMatrix,world:c.cameraWorld,glError:gl.getError(),lost:gl.isContextLost()}
   },view)
   assert.equal(camera.glError,0);assert.equal(camera.lost,false)
   const file=`${variant}-${view}.png`;await page.locator('canvas').screenshot({path:path.join(output,file)});evidence.shots[file]={sha256:sha(await readFile(path.join(output,file))),camera}
  }
  for(const key of resourceNames){if(requests[key])continue;const local=key.startsWith('/assets/')?path.join(runtime,'..',decodeURIComponent(key.slice(8))):path.join(root,decodeURIComponent(key));requests[key]=sha(await readFile(local))}
  evidence.resources[variant]=requests;evidence.errors[variant]=errors;assert.deepEqual(errors,[])
  assert.equal(requests['/assets/runtime/identity-fitted-head.glb'],sha(glb));assert.equal(requests['/assets/runtime/identity-hair.glb'],sha(hair))
  await context.close()
 }
}finally{await browser.close()}
assert.deepEqual(evidence.materials.baseline,evidence.materials.candidate)
for(const [k,v] of Object.entries(evidence.resources.baseline)){if(k!=='/assets/runtime/identity-fitted-head.glb')assert.equal(evidence.resources.candidate[k],v,`${k} changed`)}
const title=(s,w,h)=>Buffer.from(`<svg width="${w}" height="${h}"><text x="8" y="${Math.round(h*.72)}" font-family="Arial" font-size="16" fill="#e2e6e8">${s}</text></svg>`)
const inserts=[],w=1170,column=w/3;let top=34
for(const [i,t] of ['Baseline / unchanged depth','Candidate / bounded depth prior','Absolute RGB difference x8'].entries())inserts.push({input:title(t,column,34),left:i*column,top:0})
const crop={reference:{left:392,top:320,width:408,height:337},side:{left:337,top:301,width:480,height:397},profile:{left:255,top:316,width:385,height:320}}
for(const view of ['reference','side','profile']){
 const a=evidence.shots[`baseline-${view}.png`],b=evidence.shots[`candidate-${view}.png`];assert.deepEqual(a.camera,b.camera)
 const img=await Promise.all(['baseline','candidate'].map(v=>sharp(path.join(output,`${v}-${view}.png`)).extract(crop[view]).removeAlpha().raw().toBuffer()))
 const delta=Buffer.alloc(img[0].length);let mean=0,changed=0
 for(let i=0;i<delta.length;i++){const d=Math.abs(img[0][i]-img[1][i]);mean+=d;changed+=d>2?1:0;delta[i]=Math.min(255,d*8)}
 evidence.colors[view]={crop:crop[view],meanAbsoluteRgb8Bit:mean/delta.length,fractionChannelsChangedAbove2:changed/delta.length}
 inserts.push({input:title(view==='profile'?'68 degree profile':view==='side'?'Three-quarter view':'Calibrated portrait camera',w,24),left:0,top});top+=24
 const height=Math.round(crop[view].height*column/crop[view].width)
 for(const [i,raw] of [...img,delta].entries()){const out=await sharp(raw,{raw:{width:crop[view].width,height:crop[view].height,channels:3}}).resize(column,height).png().toBuffer();inserts.push({input:out,left:i*column,top})}top+=height
}
await sharp({create:{width:w,height:top,channels:3,background:'#22282b'}}).composite(inserts).png().toFile(path.join(output,'depth-comparison.png'))
await writeFile(path.join(output,'render-check.json'),JSON.stringify(evidence,null,2)+'\n');console.log(JSON.stringify(evidence.colors))
