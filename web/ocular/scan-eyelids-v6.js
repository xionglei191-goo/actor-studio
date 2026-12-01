// A sparse modifier for the frozen fitted scan. The original triangle indices,
// UVs, materials and skin mesh remain in place. Canonical dimensions are mm.
import {createScanLidNormalCorrection} from './scan-lid-normal-v6.js'
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v))
const mix=(a,b,t)=>a+(b-a)*t
const safe=(x,fallback=0)=>Number.isFinite(x)?x:fallback
const smooth=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)}

async function resource(url){
  const r=await fetch(url)
  if(!r.ok)throw Error('Eyelid binding resource '+r.status+' '+url)
  return r
}
function grid(value,levels){
  let i=0
  while(i<levels.length-2&&levels[i+1]<value)i++
  const t=clamp((value-levels[i])/(levels[i+1]-levels[i]),0,1)
  return [i,t]
}
function poseFor(p,side){
  const local=p[side.toLowerCase()]??{}
  return {b:clamp(safe(p['blink'+side],safe(local.blink,safe(p.blink))),0,1),
    yaw:clamp(safe(p['gazeYaw'+side],safe(local.yaw,safe(p.gazeYaw))),-.66,.66),
    pitch:clamp(safe(p['gazePitch'+side],safe(local.pitch,safe(p.gazePitch))),-.48,.48),
    wetness:clamp(safe(p['meniscusWetness'+side],safe(local.meniscusWetness,safe(p.meniscusWetness,NaN))),0,1)}
}
function names(model){
  const all=new Map()
  model.traverse(o=>{if(o.isMesh)all.set(o.name.replaceAll('_',' '),o)})
  return all
}
function decodeShifts(raw,offset,count,scale){
  if(offset===undefined)return null
  const q=new Int16Array(raw,offset,count*2),out=new Float32Array(count*2)
  for(let i=0;i<out.length;i++)out[i]=q[i]*scale
  return out
}
function bindRecord(T,meshes,rec,raw,meta,deferNormals){
  const mesh=meshes.get(rec.mesh)
  if(!mesh)throw Error('Missing scan part '+rec.mesh)
  const pos=mesh.geometry.attributes.position,normal=mesh.geometry.attributes.normal
  if(pos.count!==rec.vertexCount)throw Error('Scan vertex count differs for '+rec.mesh)
  for(const [i,x,y,z] of rec.neutralProbes){
    if(Math.max(Math.abs(pos.getX(i)-x),Math.abs(pos.getY(i)-y),Math.abs(pos.getZ(i)-z))>2.e-6)
      throw Error('Eyelid binding requires the fitted neutral mesh: '+rec.mesh)
  }
  ;(pos.isInterleavedBufferAttribute?pos.data:pos).setUsage(T.DynamicDrawUsage)
  ;(normal.isInterleavedBufferAttribute?normal.data:normal).setUsage(T.DynamicDrawUsage)
  const ids=new Uint32Array(raw,rec.indicesOffset,rec.count)
  const zero=new Int16Array(rec.count*6)
  const samples=rec.samples.map(o=>o==null?zero:new Int16Array(raw,o,rec.count*6))
  const shared=rec.mesh==='Head',writeNormal=!(shared&&deferNormals)
  // GLTFLoader may retain interleaved position/normal storage. Use accessor
  // methods during binding, then address the actual stride in the hot loop.
  const rawArray=a=>a.isInterleavedBufferAttribute?a.data.array:a.array
  const scalarStride=a=>a.isInterleavedBufferAttribute?a.data.stride:a.itemSize
  const scalarOffset=a=>a.isInterleavedBufferAttribute?a.offset:0
  const srcP=rawArray(pos),srcN=rawArray(normal),ps=scalarStride(pos),ns=scalarStride(normal)
  const po=scalarOffset(pos),no=scalarOffset(normal)
  const saved=new Float32Array(ids.length*6)
  let lastB=0,lastPitch=0,active=false
  function snapshot(){
    for(let q=0;q<ids.length;q++){
      const i=ids[q],p=i*ps+po,n=i*ns+no,k=q*6
      for(let j=0;j<3;j++){saved[k+j]=srcP[p+j];if(writeNormal)saved[k+3+j]=srcN[n+j]}
    }
  }
  snapshot()
  function changed(){pos.needsUpdate=true;if(writeNormal)normal.needsUpdate=true}
  function restore(){
    if(!active)return
    for(let q=0;q<ids.length;q++){
      const i=ids[q],p=i*ps+po,n=i*ns+no,k=q*6
      for(let j=0;j<3;j++){srcP[p+j]=saved[k+j];if(writeNormal)srcN[n+j]=saved[k+3+j]}
    }
    active=false;changed()
  }
  function apply(b,pitch){
    if(!shared&&b===lastB&&pitch===lastPitch)return
    lastB=b;lastPitch=pitch
    if(b===0&&pitch===0){restore();return}
    if(shared)snapshot()
    const [i,t]=grid(b,meta.blink),[j,s]=grid(pitch,meta.pitch),w=meta.blink.length
    const a=samples[j*w+i],c=samples[j*w+i+1],d=samples[(j+1)*w+i],f=samples[(j+1)*w+i+1]
    const w0=(1-t)*(1-s),w1=t*(1-s),w2=(1-t)*s,w3=t*s
    const pScale=meta.positionScaleLocal,nScale=meta.normalScale
    for(let q=0;q<ids.length;q++){
      const idx=ids[q],p=idx*ps+po,n=idx*ns+no,k=q*6
      for(let m=0;m<3;m++){
        const k1=k+m,k2=k1+3
        srcP[p+m]=saved[k1]+pScale*(w0*a[k1]+w1*c[k1]+w2*d[k1]+w3*f[k1])
        if(writeNormal)srcN[n+m]=saved[k2]+nScale*(w0*a[k2]+w1*c[k2]+w2*d[k2]+w3*f[k2])
      }
    }
    active=true;changed()
  }
  const uvScale=meta.uvShiftScale??1.e-6
  const normalMask=rec.normalMaskOffset===undefined?null:new Uint8Array(raw,rec.normalMaskOffset,rec.count)
  const creaseMask=rec.creaseMaskOffset===undefined?null:new Uint8Array(raw,rec.creaseMaskOffset,rec.count)
  const waterlineMask=rec.waterlineMaskOffset===undefined?null:new Uint8Array(raw,rec.waterlineMaskOffset,rec.count)
  const uvShift0=decodeShifts(raw,rec.uvTangentOffset,rec.count,uvScale)
  const uvShift1=decodeShifts(raw,rec.portraitUvShiftOffset,rec.count,uvScale)
  return {side:rec.side,shared,ids,mesh,apply,restore,normalMask,creaseMask,waterlineMask,uvShift0,uvShift1}
}
function eyeRotation(T,model,source,center){
  const invModel=model.matrixWorld.clone().invert()
  const original=source.matrix.clone(),base=new T.Matrix4().multiplyMatrices(invModel,source.matrixWorld)
  const parent=new T.Matrix4().multiplyMatrices(invModel,source.parent.matrixWorld).invert()
  const before=new T.Matrix4().makeTranslation(-center[0],-center[1],-center[2])
  const after=new T.Matrix4().makeTranslation(...center),temp=new T.Matrix4(),q=new T.Euler(0,0,0,'YXZ')
  let prevY=NaN,prevP=NaN
  function set(yaw,pitch){
    if(yaw===prevY&&pitch===prevP)return
    prevY=yaw;prevP=pitch
    if(yaw===0&&pitch===0)source.matrix.copy(original)
    else{
      temp.makeRotationFromEuler(q.set(-pitch,yaw,0,'YXZ'))
      source.matrix.copy(parent).multiply(after).multiply(temp).multiply(before).multiply(base)
    }
    source.matrix.decompose(source.position,source.quaternion,source.scale);source.matrixWorldNeedsUpdate=true
  }
  return set
}

export async function attachScanEyelidsV6(T,model,options={}){
  const url=options.metadataUrl??'/assets/runtime/scan-eyelids-v6.json'
  const meta=options.metadata??await (await resource(url)).json()
  if(meta.schema!=='scan-eyelids.v6')throw Error('Unsupported scan eyelid binding')
  if(options.sourceSHA256&&options.sourceSHA256!==meta.sourceSHA256)throw Error('Scan source hash mismatch')
  let raw=options.buffer
  if(!raw){
    const response=await resource(new URL(meta.file,new URL(url,location.href)))
    raw=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
  }
  if(raw.byteLength!==meta.byteLength)throw Error('Incomplete scan eyelid binding')
  const all=names(model),records=meta.meshes.map(r=>bindRecord(T,all,r,raw,meta,options.deferNormals===true))
  const headIds=records.filter(r=>r.shared)
  const lidNormals=createScanLidNormalCorrection(T,all.get('Head'),headIds,{restUnfold:options.restUnfold??0})
  // The donor uses open ribbons for each shaft. During closure a ribbon turns
  // its reverse face into view. Clone just the lash material; the brows share
  // the original material and retain their own settings.
  const lashes=all.get('Lashes'),oldLashMaterial=lashes?.material
  let lashMaterial
  if(lashes&&oldLashMaterial?.side===T.FrontSide&&options.doubleSidedLashes!==false){
    lashMaterial=oldLashMaterial.clone();lashMaterial.side=T.DoubleSide
    lashMaterial.onBeforeCompile=oldLashMaterial.onBeforeCompile
    lashMaterial.customProgramCacheKey=oldLashMaterial.customProgramCacheKey
    lashes.material=lashMaterial
  }
  // Attenuate Eye Wet additive reflection cleanly on full closure so zero bright seam
  // shines between the lashes, and boost lower-lid tear meniscus shimmer right after blink opening.
  const eyeWet=all.get('Eye Wet'),oldWetMaterial=eyeWet?.material
  let wetMaterial,postBlinkShimmer=0,peakRecentBlink=0
  if(eyeWet&&oldWetMaterial){
    wetMaterial=oldWetMaterial.clone()
    eyeWet.material=wetMaterial
  }
  const headIndices=new Uint32Array(headIds.reduce((s,r)=>s+r.ids.length,0))
  let offset=0
  for(const r of headIds){headIndices.set(r.ids,offset);offset+=r.ids.length}
  model.updateMatrixWorld(true)
  const rotations={Left:[],Right:[]}
  if(options.rotateEyes!==false){
    for(const side of ['Left','Right'])for(const part of ['Realtime Eyeball ','Lens ']){
      const object=all.get(part+side)
      if(object)rotations[side].push(eyeRotation(T,model,object,meta.eyes[side].center))
    }
  }
  let disposed=false,applied=false,states={Left:poseFor({},'Left'),Right:poseFor({},'Right')}
  function updateWetMaterial(bL,bR,wL,wR){
    if(!wetMaterial)return
    const meanBlink=.5*(bL+bR),maxBlink=Math.max(bL,bR)
    if(maxBlink>.82)peakRecentBlink=1
    else if(meanBlink<.28&&peakRecentBlink>0){postBlinkShimmer=Math.max(postBlinkShimmer,peakRecentBlink);peakRecentBlink=0}
    postBlinkShimmer*=.965
    const explicitWet=Number.isFinite(wL)||Number.isFinite(wR)?clamp(.5*((Number.isFinite(wL)?wL:.65)+(Number.isFinite(wR)?wR:.65)),0,1):null
    const openExposure=1-smooth(.38,.90,maxBlink)
    const shimmerBoost=1+.38*postBlinkShimmer+(explicitWet!==null?.28*(explicitWet-.5):0)
    const spec=clamp(openExposure*shimmerBoost,0,1.45)
    if('specularIntensity' in wetMaterial)wetMaterial.specularIntensity=spec
    wetMaterial.opacity=clamp(openExposure,0,1)
    if('roughness' in wetMaterial)wetMaterial.roughness=clamp(.12-.045*postBlinkShimmer,0.05,0.22)
  }
  function beginFrame(){
    if(disposed||!applied)return
    for(const r of headIds)r.restore()
    applied=false
  }
  function apply(p={}){
    if(disposed)return
    if(applied)beginFrame()
    states={Left:poseFor(p,'Left'),Right:poseFor(p,'Right')}
    lidNormals.setBlink(states.Left.b,states.Right.b)
    updateWetMaterial(states.Left.b,states.Right.b,states.Left.wetness,states.Right.wetness)
    for(const r of records){const s=states[r.side];r.apply(s.b,s.pitch)}
    for(const side of ['Left','Right'])for(const rotate of rotations[side])rotate(states[side].yaw,states[side].pitch)
    applied=true
  }
  function getLidProfile(which='left',count=33){
    const side=which.toLowerCase()==='left'?'Left':'Right',profile=meta.eyes[side].profile,s=states[side]
    const n=clamp(Math.floor(count),2,513),tilt=Math.sin(s.pitch),out=[]
    for(let k=0;k<n;k++){
      const t=k/(n-1),f=t*(profile.length-1),i=Math.min(Math.floor(f),profile.length-2),u=f-i
      const v=profile[i],w=profile[i+1],x=mix(v[0],w[0],u),hi=mix(v[1],w[1],u),lo=mix(v[2],w[2],u)
      const arch=Math.sin(t*Math.PI),close=lo+(hi-lo)*(.155+.035*arch)
      const top=mix(hi+tilt*3.25*arch,close-.50+tilt*.72*arch,s.b)
      const bottom=mix(lo+tilt*1.35*arch,close+.42+tilt*.72*arch,s.b)
      out.push({x,upper:Math.max(top,(top+bottom)*.5),lower:Math.min(bottom,(top+bottom)*.5)})
    }
    return out
  }
  return {beginFrame,apply,setPose:apply,getLidProfile,headIndices,lidNormals,metadata:meta,
    getStats:()=>({source:meta.sourceSHA256,headVertices:headIndices.length,states}),
    dispose(){if(disposed)return;for(const r of records)r.restore();lidNormals.dispose()
      if(lashMaterial){lashes.material=oldLashMaterial;lashMaterial.dispose()}
      if(wetMaterial){eyeWet.material=oldWetMaterial;wetMaterial.dispose()}
      for(const row of Object.values(rotations))for(const rotate of row)rotate(0,0);disposed=true}}
}
