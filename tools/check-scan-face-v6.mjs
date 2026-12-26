import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { attachScanFaceV6, createScanNormalComposer } from '../web/scan-v6/face-driver.js'

const directory='assets/private/ten24-head/runtime',out=process.argv[2]??'.cache/scan-face-check'
const source=process.env.ACTOR_CONTROL_TRACK
if(!source)throw Error('Set ACTOR_CONTROL_TRACK to reactive/frames.json from the current session check')
const hash=data=>createHash('sha256').update(data).digest('hex')
const digest=array=>hash(new Uint8Array(array.buffer,array.byteOffset,array.byteLength))
const attributeHash=(mesh,name)=>mesh.geometry.attributes[name]?digest(mesh.geometry.attributes[name].array):null
const round=x=>Math.round(x*100000)/100000
const sortedQuant=(seq,f)=>seq.toSorted((a,b)=>a-b)[Math.floor((seq.length-1)*f)]
const realFetch=globalThis.fetch
globalThis.fetch=async(url,...options)=>typeof url==='string'&&url.startsWith('face-v6:/')?new Response(await readFile(directory+'/v6/face/'+url.split('/').pop())):realFetch(url,...options)
globalThis.self=globalThis
const meshFile=await readFile(directory+'/identity-fitted-head.glb')
const {scene}=await new GLTFLoader().parseAsync(meshFile.buffer.slice(meshFile.byteOffset,meshFile.byteOffset+meshFile.byteLength),'')
scene.updateMatrixWorld(true)
const mesh=name=>scene.getObjectByName(name),p=m=>m.geometry.attributes.position.array
const rig=await attachScanFaceV6(T,scene,{baseURL:'face-v6:/'})
const head=mesh('Head'),teeth=mesh('Teeth'),tongue=mesh('Tongue'),brows=mesh('Brows'),normal=createScanNormalComposer(head,[rig.headIndices])
const manifest=rig.metadata,materials=[head,teeth,tongue,brows],matrix=m=>m.matrixWorld.elements
const original=Object.fromEntries(materials.map(m=>[m.name,Object.fromEntries(['position','normal','uv'].map(a=>[a,attributeHash(m,a)]))]))
const controls=await readFile(source)
const speech=JSON.parse(controls.toString('utf8')).filter(row=>row.clock.stage==='speaking')
const frames=[]
function oral(frame){
  const t=frame.l3_organs.tongue
  const tongue=[t.tongueTipUp,t.tongueBladeArch,t.tongueBackRetract,t.tongueDrop]
  if(!tongue.every(Number.isFinite))throw Error('Invalid tongue controls')
  return {tongue}
}
let first,utterance
for(const frame of speech){
  const c=frame.clock
  if(frames.length&&c.utterance_id!==utterance)break
  if(!frames.length){first=frame.seq;utterance=c.utterance_id}
  if(frame.seq!==first+frames.length||c.utterance_id!==utterance||c.sample_rate!==24000||c.sample_index!==400*frames.length)
    throw Error('Discontinuous BioFrame speech sample')
  if(frame.l2_face.length!==manifest.faceChannels.length||!frame.l2_face.every(x=>Number.isFinite(x)&&x>=0&&x<=1))
    throw Error('Invalid face controls')
  frames.push(Float32Array.from(frame.l2_face))
}
if(frames.length<6)throw Error('Missing speech controls')
const jaw=manifest.faceChannels.indexOf('jawOpen'),peak=frames.reduce((best,x,i,a)=>x[jaw]>a[best][jaw]?i:best,0)
const coords=(v,k,e)=>[v[k]*e[0]+v[k+1]*e[4]+v[k+2]*e[8]+e[12],v[k]*e[1]+v[k+1]*e[5]+v[k+2]*e[9]+e[13],v[k]*e[2]+v[k+1]*e[6]+v[k+2]*e[10]+e[14]]
function lips(){return manifest.geometryChecks.sampledLipVertexPairs.map(pair=>pair.map(i=>coords(p(head),3*i,matrix(head))))}
// UV splits can retain deliberately different shading normals. Compare their
// *change* in dot product instead of forcing the original scan normals equal.
function facialSeams(){
  const v=p(head),bits=new Uint32Array(v.buffer,v.byteOffset,v.length),map=new Map(),norms=head.geometry.attributes.normal.array,result=[]
  for(let i=0;i<v.length;i+=3){
    const [x,y,z]=coords(v,i,matrix(head));if(Math.abs(x)>55||y< -108||y>39||z< -23)continue
    const key=bits[i]+','+bits[i+1]+','+bits[i+2]
    if(map.has(key)){
      const j=map.get(key),dot=norms[i]*norms[j]+norms[i+1]*norms[j+1]+norms[i+2]*norms[j+2];result.push([i,j,dot])
    }else map.set(key,i)
  }
  return result
}
const seams=facialSeams()
function makeMouthRaster(m){
  const xyz=p(m),e=matrix(m),tri=m.geometry.index.array,ids=[]
  const points=new Float32Array(xyz.length),needed=new Set()
  for(let i=0;i<xyz.length;i+=3)points.set(coords(xyz,i,e),i)
  for(let j=0;j<tri.length;j+=3){
    const a=tri[j]*3,b=tri[j+1]*3,c=tri[j+2]*3
    if(Math.max(points[a],points[b],points[c])<-39||Math.min(points[a],points[b],points[c])>40||Math.max(points[a+1],points[b+1],points[c+1])<-96||Math.min(points[a+1],points[b+1],points[c+1])>-41||Math.max(points[a+2],points[b+2],points[c+2])<-62)continue
    ids.push(a,b,c);needed.add(a);needed.add(b);needed.add(c)
  }
  const triangles=Uint32Array.from(ids),verts=Uint32Array.from(needed)
  // Frontal orthographic material depth at 0.4 mm per pixel. This is a local
  // geometry check, independent of illumination, tone mapping and image parsing.
  const step=.4,x0=-26,y0=-91,w=133,h=113,depth=new Float32Array(w*h)
  return {x0,y0,w,h,step,depth,run(){
    for(const k of verts)points.set(coords(xyz,k,e),k)
    depth.fill(-Infinity)
    for(let i=0;i<triangles.length;i+=3){
      const a=triangles[i],b=triangles[i+1],c=triangles[i+2]
      const ax=(points[a]-x0)/step,ay=(points[a+1]-y0)/step,bx=(points[b]-x0)/step,by=(points[b+1]-y0)/step,cx=(points[c]-x0)/step,cy=(points[c+1]-y0)/step
      const area=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax);if(Math.abs(area)<1e-8)continue
      const x1=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),x2=Math.min(w-1,Math.floor(Math.max(ax,bx,cx)))
      const y1=Math.max(0,Math.ceil(Math.min(ay,by,cy))),y2=Math.min(h-1,Math.floor(Math.max(ay,by,cy)))
      for(let y=y1;y<=y2;y++)for(let x=x1;x<=x2;x++){
        const u=((x-ax)*(cy-ay)-(y-ay)*(cx-ax))/area,v=((bx-ax)*(y-ay)-(by-ay)*(x-ax))/area
        if(u<0||v<0||u+v>1)continue
        const d=(1-u-v)*points[a+2]+u*points[b+2]+v*points[c+2],q=y*w+x
        if(d>depth[q])depth[q]=d
      }
    }
  }}
}
const rasters=[head,teeth,tongue].map(makeMouthRaster)
function at(points,x){for(let i=1;i<points.length;i++)if(x<=points[i][0]){const [a,b]=[points[i-1],points[i]],mix=(x-a[0])/Math.max(.0001,b[0]-a[0]);return a[1]+Math.max(0,Math.min(1,mix))*(b[1]-a[1])}return points.at(-1)[1]}
function sampleDepth(points,withSection=false){
  rasters.forEach(r=>r.run())
  const [skin,enamel,mucosa]=rasters,top=points.map(v=>v[0]).toSorted((a,b)=>a[0]-b[0]),bottom=points.map(v=>v[1]).toSorted((a,b)=>a[0]-b[0])
  const left=Math.max(top[0][0],bottom[0][0])+1,right=Math.min(top.at(-1)[0],bottom.at(-1)[0])-1
  const counts=[0,0,0],outside=[0,0,0]
  for(let ix=0;ix<skin.w;ix++){
    const x=skin.x0+ix*skin.step;if(x<left||x>right)continue
    const lo=at(bottom,x),hi=at(top,x)
    for(let iy=0;iy<skin.h;iy++){
      const q=iy*skin.w+ix,y=skin.y0+iy*skin.step,a=skin.depth[q],b=enamel.depth[q],c=mucosa.depth[q]
      const label=b>a+.05&&b>=c?1:c>a+.05&&c>b?2:0
      if(label){counts[label]++;if(y<lo-1.2||y>hi+1.2)outside[label]++}
    }
  }
  const record={enamelMm2:round(counts[1]*skin.step**2),tongueMm2:round(counts[2]*skin.step**2),enamelOutsideMm2:round(outside[1]*skin.step**2),tongueOutsideMm2:round(outside[2]*skin.step**2)}
  if(withSection){
    const ix=Math.round((1-skin.x0)/skin.step),depthAt=(layer,q)=>Number.isFinite(layer.depth[q])?round(layer.depth[q]):null
    record.midlineZmm=Array.from({length:12},(_,i)=>{const y=-61-2*i,q=Math.round((y-skin.y0)/skin.step)*skin.w+ix;return {y,skin:depthAt(skin,q),teeth:depthAt(enamel,q),tongue:depthAt(mucosa,q)}})
  }
  return record
}
const fields=await readFile(directory+'/v6/face/'+manifest.dataFile),sec=manifest.sections.lowerTeeth
const lower=new Set(new Uint16Array(fields.buffer,fields.byteOffset+sec.offset,sec.count)),lowerIds=Array.from(lower),pair=[lowerIds[12],lowerIds.at(-13)]
const distance=()=>Math.hypot(...coords(p(teeth),pair[0]*3,matrix(teeth)).map((v,i)=>v-coords(p(teeth),pair[1]*3,matrix(teeth))[i]))
const oldDistance=distance(),teethRest=p(teeth).slice(),baseLips=lips(),neutralDepth=sampleDepth(baseLips)
const timing=[],normalTiming=[],gaps=[],rastersByFrame=[],n=head.geometry.attributes.normal.array
let upperMax=0,rigidityError=0,maxNormalLengthError=0,nonfiniteNormals=0,maxSeamMm=0,maxSeamNormalDotError=0,peakAperture=null
for(let i=0;i<frames.length;i++){
  rig.apply(frames[i],oral(speech[i]));normal.update();timing.push(rig.getStats().applyMs);normalTiming.push(normal.getStats().lastMs)
  const points=lips();gaps.push(points[9][0][1]-points[9][1][1]);rigidityError=Math.max(rigidityError,Math.abs(distance()-oldDistance))
  for(let v=0;v<teethRest.length/3;v++)if(!lower.has(v))for(let k=3*v;k<3*v+3;k++)upperMax=Math.max(upperMax,Math.abs(teethRest[k]-p(teeth)[k]))
  for(let v=0;v<n.length;v+=39){const len=Math.hypot(n[v],n[v+1],n[v+2]);if(!Number.isFinite(len))nonfiniteNormals++;else maxNormalLengthError=Math.max(maxNormalLengthError,Math.abs(len-1))}
  const v=p(head),scale=Math.hypot(matrix(head)[0],matrix(head)[1],matrix(head)[2])
  for(const [a,b,origDot] of seams){
    maxSeamMm=Math.max(maxSeamMm,scale*Math.hypot(v[a]-v[b],v[a+1]-v[b+1],v[a+2]-v[b+2]))
    const dot=n[a]*n[b]+n[a+1]*n[b+1]+n[a+2]*n[b+2];maxSeamNormalDotError=Math.max(maxSeamNormalDotError,Math.abs(origDot-dot))
  }
  if(i===peak)peakAperture={...rig.getOralAperture()}
  rastersByFrame.push({frame:i,...sampleDepth(points,i===peak)})
}
rig.apply({jawOpen:.32});normal.update()
const jawOnly={jaw:.32,aperture:{...rig.getOralAperture()},...sampleDepth(lips(),true)}
// Full control track. A plausible centre height alone can hide both
// penetration in other poses and a gap near either corner during a seal.
const contact={speechFrames:speech.length,pairs:baseLips.length,seals:0,crossings:0,
  minGapMm:Infinity,maxSealedGapMm:0,visibleTeethAtSealMm2:0,visibleTongueAtSealMm2:0}
for(const frame of speech){
  rig.apply(frame.l2_face,oral(frame))
  const points=lips(),height=points.map(([u,l])=>u[1]-l[1])
  if(!height.every(Number.isFinite))throw Error('Nonfinite lip geometry')
  const smallest=Math.min(...height)
  contact.minGapMm=Math.min(smallest,contact.minGapMm)
  if(smallest<-.01)contact.crossings++
  if(frame.l3_organs.bilabial_seal>=.65){
    contact.seals++
    contact.maxSealedGapMm=Math.max(contact.maxSealedGapMm,...height)
    const depth=sampleDepth(points)
    contact.visibleTeethAtSealMm2=Math.max(contact.visibleTeethAtSealMm2,depth.enamelMm2)
    contact.visibleTongueAtSealMm2=Math.max(contact.visibleTongueAtSealMm2,depth.tongueMm2)
  }
}
rig.reset();normal.update()
const reset=Object.fromEntries(materials.map(m=>[m.name,Object.fromEntries(['position','normal','uv'].map(a=>[a,original[m.name][a]===attributeHash(m,a)]))]))
const q=seq=>({min:round(Math.min(...seq)),p50:round(sortedQuant(seq,.5)),p95:round(sortedQuant(seq,.95)),max:round(Math.max(...seq))})
const values=(k)=>rastersByFrame.map(x=>x[k]),maxOutsideTeeth=Math.max(...values('enamelOutsideMm2')),maxOutsideTongue=Math.max(...values('tongueOutsideMm2'))
const record={fittedGLB:hash(meshFile),sourceSample:hash(controls),fields:manifest.fieldsSHA256,sample:{utterance,frames:frames.length,channels:manifest.faceChannels.length,fps:60,seconds:frames.length/60,peakJawFrame:peak,peakJaw:round(frames[peak][jaw])},restoredByteExact:reset,rig:rig.getStats(),normalComposer:normal.getStats(),localPerformanceMs:{face:q(timing),normal:q(normalTiming),timingScope:'Node CPU; excludes GPU, glTF loading and depth audit'},geometry:{centerGapMm:{rest:round(baseLips[9][0][1]-baseLips[9][1][1]),...q(gaps),atPeak:round(gaps[peak])},upperTeethMaxMoveLocalUnits:upperMax,lowerTeethPairErrorMm:round(rigidityError),sampledNormalLengthMaxError:maxNormalLengthError,nonfiniteSampledNormals:nonfiniteNormals,frontalVisibleGeometry:{scope:'Central region between the 19 tracked margins, 1 mm inset horizontally. Orthographic +Z, 0.4 mm grid; outside allowance 1.2 mm vertically. Does not test all oblique contacts.',neutral:neutralDepth,atPeak:rastersByFrame[peak],maximumEnamelOutsideMm2:maxOutsideTeeth,maximumTongueOutsideMm2:maxOutsideTongue,frames:rastersByFrame}}}
record.geometry.jawOnly=jawOnly;record.geometry.samplePeakAperture=peakAperture
record.geometry.contact=contact
if(contact.crossings||contact.maxSealedGapMm>.5||contact.visibleTeethAtSealMm2>.8||contact.visibleTongueAtSealMm2>.8)process.exitCode=1
record.geometry.facialSeams={pairs:seams.length,maxSeparationMm:maxSeamMm,maxChangeInNormalDot:maxSeamNormalDotError}
record.sourceSHA256=Object.fromEntries(await Promise.all(['tools/build-scan-face-v6.py','tools/check-scan-face-v6.mjs','tools/check_performance_session.py','web/scan-v6/face-driver.js','assets/rig.json','assets/detailed-actor.glb','assets/detail/graph-source.npz',`${directory}/v6/face/face-fields.bin`,`${directory}/v6/face/face-fields.json`].map(async f=>[f,hash(await readFile(f))])))
await mkdir(out,{recursive:true});await writeFile(out+'/motion-check.json',JSON.stringify(record,null,2)+'\n')
console.log(JSON.stringify({...record,geometry:{...record.geometry,frontalVisibleGeometry:{...record.geometry.frontalVisibleGeometry,frames:undefined}}}))
if(Object.values(reset).some(x=>Object.values(x).some(v=>!v))||upperMax||rigidityError>.001||nonfiniteNormals||maxNormalLengthError>.001||maxOutsideTeeth>.8||maxOutsideTongue>.8||maxSeamMm>.001||maxSeamNormalDotError>.0001)process.exitCode=1
