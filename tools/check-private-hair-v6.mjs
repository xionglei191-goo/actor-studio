import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {mkdir,readFile,writeFile} from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {chromium} from 'playwright-core'
import sharp from 'sharp'

const project=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const nativeSpot=process.env.HAIR_NATIVE_SPOT==='1'
const output=path.join(project,'evidence/eyelid-v6/hair',...(nativeSpot?['native']:[]))
const assets=path.join(project,'assets/private/ten24-head/runtime')
const url=process.env.PRIVATE_HEAD_URL || 'http://127.0.0.1:8766/'
const driver=process.env.HAIR_ANGLE || 'swiftshader'
const variants=process.argv.length>2?process.argv.slice(2):['v5','v6']
await mkdir(output,{recursive:true})
if(process.argv.includes('--review-only')){await makeBoards();process.exit(0)}
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:[`--use-angle=${driver}`,...(driver==='swiftshader'?['--enable-unsafe-swiftshader']:[])]})
const sha=b=>createHash('sha256').update(b).digest('hex')
try{
 for(const variant of variants){
  assert(['v5','v6'].includes(variant))
  const bytes=await readFile(path.join(assets,variant==='v5'?'identity-hair.glb':'v6/identity-hair.glb'))
  const context=await browser.newContext({viewport:{width:1400,height:1000},deviceScaleFactor:1}),page=await context.newPage(),errors=[]
  page.on('pageerror',e=>errors.push(String(e)))
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
  await page.route('**/assets/runtime/identity-hair.glb',r=>r.fulfill({status:200,contentType:'model/gltf-binary',body:bytes}))
  const request=page.waitForResponse(r=>new URL(r.url()).pathname==='/assets/runtime/identity-hair.glb',{timeout:120000})
  await page.goto(url+'?identity=fitted&view=reference',{waitUntil:'networkidle',timeout:120000})
  await page.waitForFunction(()=>window.headStudy?.ready&&window.headStudy?.hair,null,{timeout:120000})
  assert.equal(sha(await (await request).body()),sha(bytes))
  await page.evaluate(async()=>{
   const app=window.headStudy
   // Three exposes glTF material extras through userData. A translucent root
   // must not project a rectangular opaque shadow onto the visible forehead.
   app.hair.traverse(o=>{if(o.isMesh&&o.material.userData.castShadow===false)o.castShadow=false})
   await app.set({angle:-38,exposure:1,diffusion:true,normal:true,identityColor:true,hair:true})
  })
  const shots={}
  for(const material of ['actual','clay']){
   await page.evaluate(mode=>{
    if(mode!=='clay')return
    window.headStudy.hair.traverse(o=>{if(!o.isMesh)return
     const m=o.material.clone();m.map=null;m.normalMap=null;m.alphaMap=null;m.vertexColors=false;m.alphaTest=0;m.transparent=false
     m.color.setRGB(.38,.38,.38);m.roughness=.72;m.metalness=0;if('specularIntensity' in m)m.specularIntensity=.12;m.needsUpdate=true;o.material=m
    })
   },material)
   const views=nativeSpot?(material==='clay'?['reference']:['reference','profile']):['reference','side','profile']
   for(const angle of views){
    const camera=await page.evaluate(async angle=>{
     const app=window.headStudy;await app.view(angle==='profile'?'side':angle)
     if(angle==='profile'){
      // Freeze orbit controls once an explicit 68-degree camera is in place.
      app.settings.view='reference';app.camera.position.set(770*Math.sin(68*Math.PI/180),4,770*Math.cos(68*Math.PI/180)-62)
      app.camera.lookAt(0,-25,-62);app.camera.updateMatrixWorld()
     }
     app.render();const pose=app.cameraData();return {projection:pose.projectionMatrix,world:pose.cameraWorld,width:pose.width,height:pose.height}
    },angle)
    const file=`${variant}-${material}-${angle}.png`;await page.locator('canvas').screenshot({path:path.join(output,file)})
    shots[file]={camera,pngSHA256:sha(await readFile(path.join(output,file)))}
   }
  }
  const webgl=await page.evaluate(()=>{const gl=window.headStudy.renderer.getContext();const ext=gl.getExtension('WEBGL_debug_renderer_info');return {error:gl.getError(),contextLost:gl.isContextLost(),renderer:ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER)}})
  assert.equal(webgl.error,0);assert.equal(webgl.contextLost,false);assert.deepEqual(errors,[])
  await writeFile(path.join(output,`${variant}-webgl.json`),JSON.stringify({variant,url,driver,assetSHA256:sha(bytes),webgl,shots,errors},null,2)+'\n')
  await context.close();console.log(variant,sha(bytes),webgl.renderer)
 }
 if(variants.includes('v6')){
  const previous=JSON.parse(await readFile(path.join(output,'v5-webgl.json'),'utf8'))
  const current=JSON.parse(await readFile(path.join(output,'v6-webgl.json'),'utf8'))
  for(const [file,shot] of Object.entries(current.shots))assert.deepEqual(shot.camera,previous.shots[file.replace('v6-','v5-')].camera)
  if(!nativeSpot)await makeBoards()
 }
}finally{await browser.close()}

async function makeBoards(){
 const width=1070,band=30
 const label=(text,w,h,size)=>Buffer.from(`<svg width="${w}" height="${h}"><text x="10" y="${Math.round(h*.72)}" fill="#e7e8eb" font-family="Arial" font-size="${size}">${text}</text></svg>`)
 for(const [name,rows] of [
  ['hairline-comparison',[
   {what:'Photo camera / rendered hair materials',angle:'reference',mat:'actual',crop:{left:310,top:115,width:560,height:225},height:206},
   {what:'Photo camera / identical neutral clay',angle:'reference',mat:'clay',crop:{left:310,top:115,width:560,height:225},height:206}]],
  ['profile-comparison',[
   {what:'68 degree profile / rendered hair materials',angle:'profile',mat:'actual',crop:{left:90,top:0,width:1050,height:930},height:440},
   {what:'Temples and ends / rendered hair materials',angle:'side',mat:'actual',crop:{left:720,top:360,width:360,height:560},height:362}]]
 ]){
  const layers=[];let y=32
  layers.push({input:label('V5 / frozen',width/2,32,19),left:0,top:0},{input:label('V6',width/2,32,19),left:width/2,top:0})
  for(const row of rows){
   layers.push({input:label(row.what,width,band,15),left:0,top:y});y+=band
   for(const [i,v] of ['v5','v6'].entries()){
    const im=await sharp(path.join(output,`${v}-${row.mat}-${row.angle}.png`)).extract(row.crop).resize(width/2,row.height,{fit:'contain',background:'#202529'}).png().toBuffer()
    layers.push({input:im,left:i*width/2,top:y})
   }
   y+=row.height
  }
  await sharp({create:{width,height:y,channels:3,background:'#202529'}}).composite(layers).png().toFile(path.join(output,`${name}.png`))
 }
 const proof={method:'Neutral clay at the calibrated portrait camera. Average 8-bit luminance across x=[370,450) and [720,810) on the two lateral ends of the old transverse crease. Scan y=213..240 for the maximum deficit relative to the mean of y-6 and y+6. This measures only the old horizontal artifact.',renders:{}}
 for(const [label,folder] of [['software',output],['native',path.join(output,'native')]]){
  try{
   const report={}
   for(const v of ['v5','v6']){
    const status=JSON.parse(await readFile(path.join(folder,`${v}-webgl.json`),'utf8'))
    const file=`${v}-clay-reference.png`,bytes=await readFile(path.join(folder,file))
    assert.equal(createHash('sha256').update(bytes).digest('hex'),status.shots[file].pngSHA256)
    const {data,info}=await sharp(bytes).removeAlpha().raw().toBuffer({resolveWithObject:true})
    const yMean=y=>{let sum=0,count=0;for(const [lo,hi] of [[370,450],[720,810]])for(let x=lo;x<hi;x++){const i=(y*info.width+x)*info.channels;sum+=.299*data[i]+.587*data[i+1]+.114*data[i+2];count++}return sum/count}
    let deficit=-Infinity,scanY=null
    for(let y=213;y<=240;y++){const d=(yMean(y-6)+yMean(y+6))/2-yMean(y);if(d>deficit){deficit=d;scanY=y}}
    report[v]={maximumCreaseDeficit8Bit:+deficit.toFixed(3),scanY,renderer:status.webgl.renderer,assetSHA256:status.assetSHA256,frames:Object.keys(status.shots).length,errors:status.errors}
   }
   proof.renders[label]=report
  }catch(e){if(e.code!=='ENOENT')throw e}
 }
 proof.visualReview=['v5 showed a horizontal border traversing the cap in color and clay. It has disappeared at both views in v6.','In the 68-degree shot the anterior opening follows the forehead and the tips break into distinct groups. There is still a broad rear mass, a cool patch, and a few individually conspicuous long flyaways.','The portrait constrains the front. The profile/back are a modeled hypothesis; the asset is static.']
 proof.sourceDigests={}
 for(const script of ['tools/fit-private-hair-v6.py','tools/check-private-hair-v6.mjs'])proof.sourceDigests[script]=createHash('sha256').update(await readFile(path.join(project,script))).digest('hex')
 await writeFile(path.join(output,'hair-review.json'),JSON.stringify(proof,null,2)+'\n')
}
