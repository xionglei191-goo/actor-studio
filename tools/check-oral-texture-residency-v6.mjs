import {chromium} from 'playwright-core'
import sharp from 'sharp'
import {mkdir,writeFile} from 'node:fs/promises'
const out='evidence/head-stage-v6/oral-textures';await mkdir(out,{recursive:true})
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11']})
const images={},rows={}
try{
 for(const variant of ['source','2k']){
  const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[]
  page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
  await page.goto('http://127.0.0.1:8767/?mouthTextures='+variant,{waitUntil:'networkidle',timeout:120000})
  await page.waitForFunction(()=>headStage?.ready&&headStage.rig,null,{timeout:120000})
  rows[variant]=await page.evaluate(async()=>{
   const h=headStage;h.setAutomation(true);await h.set({view:'face',manual:true,jaw:.32,blink:0,pupil:3.4});h.step()
   // Identical mouth close-up, measured in the head's canonical millimetres.
   h.camera.position.set(0,-69,255);h.camera.lookAt(0,-69,25);h.camera.updateMatrixWorld();h.render()
   const textureInfo=h.snapshot().textures;let estimatedRGBA8Bytes=0
   for(const [name,t] of Object.entries(textureInfo))if(name.startsWith('Mouth/'))estimatedRGBA8Bytes+=t.residentSize[0]*t.residentSize[1]*4*4/3
   return{textures:textureInfo,estimatedRGBA8Bytes,glError:h.renderer.getContext().getError()}
  })
  images[variant]=await page.locator('canvas').screenshot({path:`${out}/${variant}.png`});rows[variant].errors=errors
  await page.close()
 }
 const a=await sharp(images.source).raw().toBuffer({resolveWithObject:true}),b=await sharp(images['2k']).raw().toBuffer()
 let sum=0,over2=0,max=0;const differences=[]
 // Crop to the oral region; untouched face/eyes would dilute this comparison.
 for(let y=300;y<650;y++)for(let x=250;x<900;x++){
  let pixel=0;for(let c=0;c<3;c++){const d=Math.abs(a.data[(y*a.info.width+x)*a.info.channels+c]-b[(y*a.info.width+x)*a.info.channels+c]);sum+=d;max=Math.max(max,d);pixel=Math.max(pixel,d)}
  differences.push(pixel);if(pixel>2)over2++
 }
 differences.sort((x,y)=>x-y)
 const diff={pixels:differences.length,meanAbsPerChannel:sum/(differences.length*3),max,p95:differences[Math.floor(differences.length*.95)],pixelsOver2:over2}
 await writeFile(`${out}/check.json`,JSON.stringify({rows,diff,estimate:'RGBA8 plus full mip chain, allocation estimate rather than driver VRAM measurement'},null,2))
 console.log(JSON.stringify({sourceBytes:rows.source.estimatedRGBA8Bytes,residentBytes:rows['2k'].estimatedRGBA8Bytes,diff,errors:[...rows.source.errors,...rows['2k'].errors]}))
}finally{await browser.close()}
