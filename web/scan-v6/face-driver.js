const types={'<u4':Uint32Array,'<u2':Uint16Array,'<i2':Int16Array}
const crcTable=Uint32Array.from({length:256},(_,i)=>{for(let k=0;k<8;k++)i=(i&1)?0xedb88320^(i>>>1):i>>>1;return i>>>0})
function crc32(a){
  const view=new Uint8Array(a.buffer,a.byteOffset,a.byteLength)
  let v=0xffffffff;for(const byte of view)v=crcTable[(v^byte)&255]^(v>>>8)
  return ((v^0xffffffff)>>>0).toString(16).padStart(8,'0')
}
function clamp01(v){return Number.isFinite(v)?Math.min(1,Math.max(0,v)):0}
function denseAttribute(T,mesh,name){
  const a=mesh.geometry.getAttribute(name)
  if(!a||a.itemSize!==3)throw Error('Missing '+name+' on '+mesh.name)
  if(!a.isInterleavedBufferAttribute&&a.array instanceof Float32Array)return a
  const raw=new Float32Array(a.count*3)
  for(let i=0;i<a.count;i++)raw.set([a.getX(i),a.getY(i),a.getZ(i)],3*i)
  const dense=new T.BufferAttribute(raw,3);mesh.geometry.setAttribute(name,dense);return dense
}
async function fetchOK(url){
  const r=await fetch(url);if(!r.ok)throw new Error('Could not load '+url+' ('+r.status+')');return r
}
function addBasis(out,buf,channels,values,scale){
  out.fill(0)
  for(let i=0;i<channels.length;i++){
    const w=values[channels[i]]*scale;if(!w)continue
    const start=i*out.length
    for(let j=0;j<out.length;j++)out[j]+=w*buf[start+j]
  }
}
function addIndexedBasis(out,buf,indices,channels,values,scale){
  out.fill(0)
  const stride=out.length
  for(let i=0;i<indices.length;i++){
    const k=indices[i],w=values[channels[k]]*scale;if(!w)continue
    const start=k*stride
    for(let j=0;j<stride;j++)out[j]+=w*buf[start+j]
  }
}
function oralPart(T,mesh,ids,matrix,hydrostat=null){
  const p=denseAttribute(T,mesh,'position'),n=denseAttribute(T,mesh,'normal'),base=p.array.slice(),normal=n.array.slice()
  const local=new T.Matrix4().set(...matrix.flat()),inverse=local.clone().invert(),combined=new T.Matrix4(),normalMatrix=new T.Matrix3()
  const stride=base.length,modeCount=hydrostat?hydrostat.modes:0
  function apply(rigid,weights=null){
    combined.copy(inverse).multiply(rigid).multiply(local);normalMatrix.getNormalMatrix(combined)
    const m=combined.elements,r=normalMatrix.elements
    const hasSoft=hydrostat&&weights&&weights.some(w=>w>1e-7)
    for(let i=0;i<ids.length;i++){
      const k=3*ids[i]
      let x=base[k],y=base[k+1],z=base[k+2],nx=normal[k],ny=normal[k+1],nz=normal[k+2]
      if(hasSoft){
        for(let mode=0;mode<modeCount;mode++){
          const w=weights[mode];if(!w)continue
          const s=w*hydrostat.positionUnit,h=w*hydrostat.normalUnit,off=mode*stride+k
          x+=s*hydrostat.position[off];y+=s*hydrostat.position[off+1];z+=s*hydrostat.position[off+2]
          nx+=h*hydrostat.normal[off];ny+=h*hydrostat.normal[off+1];nz+=h*hydrostat.normal[off+2]
        }
        const inv=1/(Math.hypot(nx,ny,nz)||1);nx*=inv;ny*=inv;nz*=inv
      }
      p.array[k]=m[0]*x+m[4]*y+m[8]*z+m[12];p.array[k+1]=m[1]*x+m[5]*y+m[9]*z+m[13];p.array[k+2]=m[2]*x+m[6]*y+m[10]*z+m[14]
      n.array[k]=r[0]*nx+r[3]*ny+r[6]*nz;n.array[k+1]=r[1]*nx+r[4]*ny+r[7]*nz;n.array[k+2]=r[2]*nx+r[5]*ny+r[8]*nz
    }
    p.needsUpdate=true;n.needsUpdate=true
  }
  function reset(){
    for(const id of ids){const k=id*3;for(let h=0;h<3;h++){p.array[k+h]=base[k+h];n.array[k+h]=normal[k+h]}}
    p.needsUpdate=true;n.needsUpdate=true
  }
  return {apply,reset}
}

/** Applies the learned controller's channel vector + optional 4-DOF hydrostat tongue
 * ([tipUp, bladeArch, backRetract, dropOverride]) to the fitted scan (schema 1 or 2).
 * Partitions active head rows into L3 Perioral (perioralRows) and L2 Midface/Brow
 * (midfaceRows) dirty regions so 60 Hz mouth ticks only recompute perioral vertices. */
export async function attachScanFaceV6(T,model,{baseURL='/assets/runtime/v6/face/',channelNames=null,protectedHeadIds=[]}={}){
  const m=await(await fetchOK(baseURL+'face-fields.json')).json()
  if(m.schema!==1&&m.schema!==2)throw Error('Unsupported scanned face field schema: '+m.schema)
  const bytes=await(await fetchOK(baseURL+m.dataFile)).arrayBuffer()
  const digest=await crypto.subtle.digest('SHA-256',bytes)
  if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')!==m.fieldsSHA256)throw Error('Scanned face fields failed integrity verification')
  const field=Object.fromEntries(Object.entries(m.sections).map(([key,s])=>[key,new types[s.dtype](bytes,s.offset,s.count)]))
  const target={}
  for(const name of ['Head','Brows','Teeth','Tongue']){
    const mesh=model.getObjectByName(name)
    if(!mesh?.isMesh||crc32(denseAttribute(T,mesh,'position').array)!==m.positionCRC32[name])throw Error('Scanned face source mismatch for '+name)
    target[name]=mesh
  }
  const occlusion=new Float32Array(m.headCount)
  for(let i=0;i<field.oralIds.length;i++)occlusion[field.oralIds[i]]=field.oralAO[i]/65535
  const occlusionRest=occlusion.slice()
  const oralAttr=new T.BufferAttribute(occlusion,1)
  target.Head.geometry.setAttribute('scanOralOcclusion',oralAttr)

  const portal=m.oralPortal
  for(const [name,codes] of [['Teeth',field.toothDepth],['Tongue',field.tongueDepth]]){
    target[name].geometry.setAttribute('scanOralDepth',new T.BufferAttribute(Float32Array.from(codes,v=>v*portal.depthScaleMm),1))
  }
  const head=denseAttribute(T,target.Head,'position'),brows=denseAttribute(T,target.Brows,'position')
  const headRest=head.array.slice(),browRest=brows.array.slice()
  const guidesPerioral=new Float32Array(m.guideCount*3),guidesMidface=new Float32Array(m.guideCount*3),guides=new Float32Array(m.guideCount*3),browGuide=new Float32Array(m.browGroups*3)
  const names=channelNames??m.faceChannels,source=m.faceChannels.map(n=>names.indexOf(n))
  if(source.some(i=>i<0))throw Error('Face controller is missing named channels')
  const control=new Float32Array(m.faceChannels.length),previous=new Float32Array(control.length);previous.fill(NaN)
  const prevTongue=new Float32Array(4);prevTongue.fill(NaN)

  // Partition drivenChannels into L3 perioral (mouth/jaw) vs L2 midface (brow/cheek/nose)
  const periSlots=[],midSlots=[],periChannels=[],midChannels=[]
  for(let k=0;k<m.drivenChannels.length;k++){
    const ch=m.drivenChannels[k],cname=m.faceChannels[ch]
    if(cname.startsWith('mouth')||cname.startsWith('jaw')){periSlots.push(k);periChannels.push(ch)}
    else{midSlots.push(k);midChannels.push(ch)}
  }
  const periSlotArr=Uint16Array.from(periSlots),midSlotArr=Uint16Array.from(midSlots)

  // Build active selection, perioralRows, and midfaceRows (works for both schema 1 & schema 2)
  const protectedSet=new Set(protectedHeadIds),rows=[],rowAllowed=new Uint8Array(field.headIds.length)
  for(let i=0;i<field.headIds.length;i++)if(!protectedSet.has(field.headIds[i])){rows.push(i);rowAllowed[i]=1}
  const selection=Uint32Array.from(rows),headIndices=Uint32Array.from(rows,i=>field.headIds[i])

  let perioralRows,midfaceRows
  if(field.perioralRows&&field.midfaceRows){
    const pr=[],mr=[]
    for(let i=0;i<field.perioralRows.length;i++){const r=field.perioralRows[i];if(rowAllowed[r])pr.push(r)}
    for(let i=0;i<field.midfaceRows.length;i++){const r=field.midfaceRows[i];if(rowAllowed[r])mr.push(r)}
    perioralRows=Uint32Array.from(pr);midfaceRows=Uint32Array.from(mr)
  }else{
    const gStride=m.guideCount*3,gPeri=new Uint8Array(m.guideCount),gMid=new Uint8Array(m.guideCount)
    for(const k of periSlotArr){const off=k*gStride;for(let g=0;g<m.guideCount;g++)if(field.guideDelta[off+3*g]||field.guideDelta[off+3*g+1]||field.guideDelta[off+3*g+2])gPeri[g]=1}
    for(let i=0;i<field.upperReleaseGuides.length;i++)gPeri[field.upperReleaseGuides[i]]=1
    for(const k of midSlotArr){const off=k*gStride;for(let g=0;g<m.guideCount;g++)if(field.guideDelta[off+3*g]||field.guideDelta[off+3*g+1]||field.guideDelta[off+3*g+2])gMid[g]=1}
    const pr=[],mr=[]
    for(const r of selection){
      const s=4*r,a=field.headGuides[s],b=field.headGuides[s+1],c=field.headGuides[s+2],d=field.headGuides[s+3]
      if(gPeri[a]||gPeri[b]||gPeri[c]||gPeri[d])pr.push(r)
      if(gMid[a]||gMid[b]||gMid[c]||gMid[d])mr.push(r)
    }
    perioralRows=Uint32Array.from(pr);midfaceRows=Uint32Array.from(mr)
  }
  const perioralHeadIndices=Uint32Array.from(perioralRows,r=>field.headIds[r])
  const midfaceHeadIndices=Uint32Array.from(midfaceRows,r=>field.headIds[r])
  // Attach sub-region metadata to headIndices so createScanNormalComposer can also auto-partition 2-arg callers
  headIndices.perioral=perioralHeadIndices;headIndices.midface=midfaceHeadIndices

  const teeth=oralPart(T,target.Teeth,field.lowerTeeth,m.jaw.teethMatrix)
  const isV2=m.schema>=2&&field.tongueBasis&&field.tongueBasisNormals
  const tongueHydrostat=isV2
    ?{modes:4,position:field.tongueBasis,normal:field.tongueBasisNormals,positionUnit:m.localUnitsPerCode,normalUnit:m.tongueHydrostat.normalCodeScale}
    :{modes:1,position:field.tongueSoft,normal:field.tongueSoftNormals,positionUnit:m.localUnitsPerCode,normalUnit:m.tongueSoft.normalCodeScale}
  const tongue=oralPart(T,target.Tongue,Uint16Array.from({length:m.tongueCount},(_,i)=>i),m.jaw.tongueMatrix,tongueHydrostat)

  const openIndex=m.faceChannels.indexOf('jawOpen'),closeIndex=m.faceChannels.indexOf('mouthClose')
  const pivot=new T.Vector3().fromArray(m.jaw.pivotMm),rotvec=new T.Vector3(),delta=new T.Vector3(),point=new T.Vector3(),rotatedPivot=new T.Vector3(),q=new T.Quaternion(),rigid=new T.Matrix4()
  const aperture={halfWidthMm:portal.restHalfWidthMm,halfHeightMm:0}
  const localToScan=new T.Matrix4().set(...m.headMatrix.flat()).elements

  // A full mouthClose cancels an open jaw in the scanned blendshapes.
  // The speech model may request the same seal with the jaw already shut.
  // Project the combined deformation to first contact along the *3D* closing
  // field. This also removes its forward component, without moving the teeth.
  function lipConstraint(){
    const slot=m.drivenChannels.indexOf(closeIndex)
    if(slot<0)throw Error('Missing scanned lip closure field')
    const basis=new Float32Array(headRest.length),rows=[]
    const off=slot*guides.length,links=field.headGuides,w=field.headWeights
    // Bake the exact 3D closing vector once per skin vertex. Rest positions
    // keep UV seam duplicates on the same part of the lip throughout speech.
    for(const row of perioralRows){
      const i=field.headIds[row]*3,s=row*4
      const scale=m.localUnitsPerCode*field.headFalloff[row]/(65535*65535)
      for(let j=0;j<4;j++){
        const base=off+3*links[s+j],weight=w[s+j]*scale
        for(let k=0;k<3;k++)basis[i+k]+=weight*field.guideDelta[base+k]
      }
      if(basis[i]||basis[i+1]||basis[i+2])rows.push(i)
    }
    const x=i=>localToScan[0]*headRest[i]+localToScan[4]*headRest[i+1]+localToScan[8]*headRest[i+2]
    const y=(a,i)=>localToScan[1]*a[i]+localToScan[5]*a[i+1]+localToScan[9]*a[i+2]
    const probes=[]
    for(const [u,l] of m.geometryChecks?.sampledLipVertexPairs??portal.centralPairs){
      const top=3*u,bottom=3*l,travel=y(basis,bottom)-y(basis,top)
      if(travel>0)probes.push({top,bottom,travel,left:Math.min(x(top),x(bottom)),right:Math.max(x(top),x(bottom))})
    }
    probes.sort((a,b)=>a.left-b.left)
    if(!probes.length)return ()=>false
    // Each opposing pair uses one contact pressure. Vary it continuously
    // across the intervening tissue so a central seal cannot pull the two
    // corners apart. The projection is inactive wherever the lips are open.
    const knots=new Uint16Array(rows.length),mix=new Float32Array(rows.length)
    const depth=new Float32Array(probes.length+1)
    for(let j=0;j<rows.length;j++){
      const pos=x(rows[j])
      let k=0
      while(k+1<probes.length&&pos>=probes[k+1].left)k++
      knots[j]=k
      if(k+1<probes.length&&pos>probes[k].right){
        mix[j]=(pos-probes[k].right)/(probes[k+1].left-probes[k].right)
      }
    }
    return out=>{
      let active=false
      for(let i=0;i<probes.length;i++){
        const {top,bottom,travel}=probes[i]
        depth[i]=Math.max(0,(y(out,bottom)-y(out,top))/travel)
        if(depth[i])active=true
      }
      if(active)for(let j=0;j<rows.length;j++){
        const i=rows[j],k=knots[j],excess=depth[k]+mix[j]*(depth[k+1]-depth[k])
        for(let a=i;a<i+3;a++)out[a]-=excess*basis[a]
      }
      return active
    }
  }
  const constrainLips=lipConstraint()
  let lastContact=false

  function updateDynamicOralAO(){
    const openness=Math.min(1,aperture.halfHeightMm/14)
    if(openness<=1e-6){
      occlusion.set(occlusionRest);oralAttr.needsUpdate=true;return
    }
    // Anterior mucosa near the open portal receives ambient light; deep buccal/commissure pockets remain occluded
    for(let i=0;i<field.oralIds.length;i++){
      const idx=field.oralIds[i],baseAO=occlusionRest[idx]
      const relief=openness*0.38*(1-baseAO)*baseAO*4
      occlusion[idx]=Math.max(0,Math.min(1,baseAO-relief))
    }
    oralAttr.needsUpdate=true
  }

  function updateAperture(){
    const vertex=head.array,toAxis=(id,axis)=>{const k=id*3;return vertex[k]*localToScan[axis]+vertex[k+1]*localToScan[axis+4]+vertex[k+2]*localToScan[axis+8]}
    let height=0
    for(const [upper,lower] of portal.centralPairs)height+=toAxis(upper,1)-toAxis(lower,1)
    aperture.halfWidthMm=.5*Math.abs(toAxis(portal.commissures[1],0)-toAxis(portal.commissures[0],0))
    aperture.halfHeightMm=.5*Math.max(0,height/portal.centralPairs.length-portal.restMeasuredHeightMm)
    updateDynamicOralAO()
  }

  const tongueWeights=new Float32Array(4)
  let lastDirtyMask=0
  const stats={
    changedFrames:0,
    headVertices:headIndices.length,
    perioralVertices:perioralRows.length,
    midfaceVertices:midfaceRows.length,
    perioralFraction:headIndices.length?perioralRows.length/headIndices.length:0,
    lastDirtyVertices:0,
    lastDirtyRegion:'none',
    lastDirtyMask:0,
    guides:m.guideCount,
    browShafts:m.browGroups,
    schema:m.schema,
    headMs:0,oralMs:0,browMs:0,applyMs:0
  }

  function writeHeadRows(periChanged,midChanged){
    if(periChanged){
      addIndexedBasis(guidesPerioral,field.guideDelta,periSlotArr,m.drivenChannels,control,m.localUnitsPerCode)
      const release=control[openIndex]*Math.max(0,1-m.upperLipRelease.mouthCloseSuppression*control[closeIndex])*m.localUnitsPerCode
      if(release)for(let i=0;i<field.upperReleaseGuides.length;i++){
        const dest=3*field.upperReleaseGuides[i],s=3*i
        guidesPerioral[dest]+=release*field.upperReleaseDelta[s]
        guidesPerioral[dest+1]+=release*field.upperReleaseDelta[s+1]
        guidesPerioral[dest+2]+=release*field.upperReleaseDelta[s+2]
      }
    }
    if(midChanged){
      addIndexedBasis(guidesMidface,field.guideDelta,midSlotArr,m.drivenChannels,control,m.localUnitsPerCode)
    }
    for(let j=0;j<guides.length;j++)guides[j]=guidesPerioral[j]+guidesMidface[j]
    // Rebuild every adjusted vertex before evaluating another pose.
    if(lastContact)periChanged=true
    const rowSubset=periChanged&&midChanged?selection:periChanged?perioralRows:midfaceRows
    lastDirtyMask=(periChanged?1:0)|(midChanged?2:0)
    stats.lastDirtyVertices=rowSubset.length
    stats.lastDirtyRegion=periChanged&&midChanged?'all':periChanged?'perioral':'midface'
    const out=head.array,links=field.headGuides,weights=field.headWeights,fade=field.headFalloff
    for(let idx=0;idx<rowSubset.length;idx++){
      const row=rowSubset[idx],k=field.headIds[row]*3,s=4*row,a=3*links[s],b=3*links[s+1],c=3*links[s+2],d=3*links[s+3]
      const unit=fade[row]/(65535*65535),wa=weights[s]*unit,wb=weights[s+1]*unit,wc=weights[s+2]*unit,wd=weights[s+3]*unit
      out[k]=headRest[k]+wa*guides[a]+wb*guides[b]+wc*guides[c]+wd*guides[d]
      out[k+1]=headRest[k+1]+wa*guides[a+1]+wb*guides[b+1]+wc*guides[c+1]+wd*guides[d+1]
      out[k+2]=headRest[k+2]+wa*guides[a+2]+wb*guides[b+2]+wc*guides[c+2]+wd*guides[d+2]
    }
    head.needsUpdate=true
    lastContact=constrainLips(out)
    if(lastContact&&!periChanged){
      lastDirtyMask=3;stats.lastDirtyVertices=selection.length;stats.lastDirtyRegion='all'
    }
    if(periChanged||lastContact)updateAperture()
  }

  function computeTongueWeights(tongueOpt){
    const jawOpen=control[openIndex]
    const defaultDrop=(1-Math.exp(-2.8*jawOpen))/(1-Math.exp(-2.8))
    if(!isV2){
      const drop=tongueOpt&&Number.isFinite(tongueOpt[3])?clamp01(tongueOpt[3]):defaultDrop
      tongueWeights[0]=drop;tongueWeights[1]=0;tongueWeights[2]=0;tongueWeights[3]=0
      return
    }
    const rawTip=tongueOpt?clamp01(tongueOpt[0]):0
    const rawBlade=tongueOpt?clamp01(tongueOpt[1]):0
    const rawBack=tongueOpt?clamp01(tongueOpt[2]):0
    // Lever-aware palatal headroom from jaw opening (tip has longest lever arm from condylar hinge;
    // blade and velar dorsum have shorter lever arms beneath the posterior hard palate).
    const tipUp=rawTip*Math.min(1,2.45*jawOpen)
    const bladeArch=rawBlade*Math.min(1,1.85*jawOpen)
    const backRetract=rawBack*Math.min(1,1.65*jawOpen)
    const activeSum=tipUp+bladeArch+backRetract
    const norm=activeSum>1?1/activeSum:1
    const hasDropOverride=tongueOpt&&tongueOpt.length>=4&&tongueOpt[3]!==null&&tongueOpt[3]!==undefined&&Number.isFinite(tongueOpt[3])
    const rawDrop=hasDropOverride?clamp01(tongueOpt[3])*Math.min(1,0.15+2.5*jawOpen):defaultDrop*(1-0.78*Math.max(tipUp,bladeArch,backRetract))
    tongueWeights[0]=rawDrop
    tongueWeights[1]=tipUp*norm
    tongueWeights[2]=bladeArch*norm
    tongueWeights[3]=backRetract*norm
  }

  function writeOral(){
    rotvec.set(0,0,0);delta.set(0,0,0)
    for(const action of m.jaw.channels){
      const w=control[action.channel];if(!w)continue
      rotvec.addScaledVector(point.fromArray(action.rotvec),w);delta.addScaledVector(point.fromArray(action.shiftAtPivot),w)
    }
    const angle=rotvec.length()
    const anyTongue=tongueWeights[0]>1e-9||tongueWeights[1]>1e-9||tongueWeights[2]>1e-9||tongueWeights[3]>1e-9
    if(angle+delta.length()<1e-9&&!anyTongue){teeth.reset();tongue.reset();return}
    if(angle)q.setFromAxisAngle(rotvec.multiplyScalar(1/angle),angle);else q.identity()
    rigid.makeRotationFromQuaternion(q);rigid.setPosition(point.copy(pivot).sub(rotatedPivot.copy(pivot).applyQuaternion(q)).add(delta))
    if(angle+delta.length()<1e-9)teeth.reset();else teeth.apply(rigid)
    tongue.apply(rigid,tongueWeights)
  }

  function reset(){
    const t0=performance.now()
    control.fill(0);previous.set(control)
    tongueWeights.fill(0);prevTongue.set(tongueWeights)
    guidesPerioral.fill(0);guidesMidface.fill(0);guides.fill(0);browGuide.fill(0)
    lastContact=false
    head.array.set(headRest);head.needsUpdate=true
    brows.array.set(browRest);brows.needsUpdate=true
    occlusion.set(occlusionRest);oralAttr.needsUpdate=true
    aperture.halfWidthMm=portal.restHalfWidthMm;aperture.halfHeightMm=0
    teeth.reset();tongue.reset()
    lastDirtyMask=3
    stats.changedFrames++;stats.lastDirtyVertices=selection.length;stats.lastDirtyRegion='all';stats.lastDirtyMask=3
    stats.headMs=0;stats.browMs=0;stats.oralMs=0;stats.applyMs=performance.now()-t0
    return 3
  }

  function apply(face,{tongue:tongueOpt=null}={}){
    if(face===null)return reset()
    const t0=performance.now()
    for(let i=0;i<control.length;i++){
      const v=ArrayBuffer.isView(face)||Array.isArray(face)?face[source[i]]:face?.[m.faceChannels[i]]
      control[i]=clamp01(v)
    }
    computeTongueWeights(tongueOpt)
    const periChanged=periChannels.some(ch=>control[ch]!==previous[ch])
    const midChanged=midChannels.some(ch=>control[ch]!==previous[ch])
    const headChanged=periChanged||midChanged
    const browChanged=m.browChannels.some(i=>control[i]!==previous[i])
    const jawChanged=m.jaw.channels.some(a=>control[a.channel]!==previous[a.channel])
    const tongueChanged=tongueWeights.some((v,i)=>v!==prevTongue[i])

    if(!headChanged&&!browChanged&&!jawChanged&&!tongueChanged){
      lastDirtyMask=0;stats.lastDirtyVertices=0;stats.lastDirtyRegion='none';stats.lastDirtyMask=0
      stats.applyMs=performance.now()-t0;return 0
    }
    if(headChanged){
      writeHeadRows(periChanged,midChanged)
    }else{
      lastDirtyMask=0;stats.lastDirtyVertices=0;stats.lastDirtyRegion='none'
    }
    stats.lastDirtyMask=lastDirtyMask
    const t1=performance.now()
    if(browChanged){
      addBasis(browGuide,field.browDelta,m.browChannels,control,m.localUnitsPerCode)
      const out=brows.array
      for(let i=0;i<field.browGroup.length;i++){
        const g=3*field.browGroup[i],k=3*i
        out[k]=browRest[k]+browGuide[g];out[k+1]=browRest[k+1]+browGuide[g+1];out[k+2]=browRest[k+2]+browGuide[g+2]
      }
      brows.needsUpdate=true
    }
    const t2=performance.now()
    if(jawChanged||tongueChanged)writeOral()
    previous.set(control);prevTongue.set(tongueWeights)
    stats.changedFrames++;stats.headMs=t1-t0;stats.browMs=t2-t1;stats.oralMs=performance.now()-t2;stats.applyMs=performance.now()-t0
    return lastDirtyMask||(browChanged||jawChanged||tongueChanged?0:0)
  }

  return {
    headMatrix: m.headMatrix,
    headIndices,
    perioralHeadIndices,
    midfaceHeadIndices,
    perioralRows,
    midfaceRows,
    apply,
    reset,
    get lastDirtyMask(){return lastDirtyMask},
    getOralAperture:()=>aperture,
    getStats:()=>({...stats}),
    metadata:m
  }
}

/** Preserve baked normal detail at UV splits while transporting each normal with
 * the change in direction of its local welded triangle fan.
 * Supports sub-region dirty masks via update(dirtyMask): only recomputes welded
 * triangle fans whose moving groups intersect dirtyMask, while summing complete
 * 1-ring fans for exact parity with full updates. */
export function createScanNormalComposer(mesh,regions,options={}){
  const geo=mesh.geometry,p=geo.attributes.position,n=geo.attributes.normal,index=geo.index
  if(!index||p.isInterleavedBufferAttribute||n.isInterleavedBufferAttribute)throw Error('Expected indexed dense scan surface')
  const lidFoldAttr=geo.getAttribute('scanLidFoldMask'),lidFoldArr=lidFoldAttr?.array??null
  const baseRestUnfold=options.restUnfold??0
  const smooth01=(a,b,v)=>{const t=Math.max(0,Math.min(1,(v-a)/(b-a)));return t*t*(3-2*t)}

  // Expand regions if legacy 2-element [expressions.headIndices, eyes.headIndices] has .perioral/.midface attached
  const expandedRegions=[]
  let legacyAutoSplit=false
  if(Array.isArray(regions)&&regions.length===2&&regions[0]?.perioral&&regions[0]?.midface){
    expandedRegions.push(regions[0].perioral,regions[0].midface,regions[1])
    legacyAutoSplit=true
  }else if(Array.isArray(regions)){
    for(const r of regions)expandedRegions.push(r)
  }
  const regionCount=Math.min(30,expandedRegions.length)
  const allMask=regionCount>0?((1<<regionCount)-1):1

  const vertexCount=p.count,orig=n.array.slice(),group=new Int32Array(vertexCount),lookup=new Map()
  const bits=new Uint32Array(p.array.buffer,p.array.byteOffset,p.array.length)
  for(let i=0;i<vertexCount;i++){
    const k=i*3,key=bits[k]+','+bits[k+1]+','+bits[k+2]
    if(!lookup.has(key))lookup.set(key,lookup.size);group[i]=lookup.get(key)
  }

  const movingMask=new Int32Array(lookup.size),fanMask=new Int32Array(lookup.size),ix=index.array
  for(let r=0;r<regionCount;r++){
    const ids=expandedRegions[r],bit=1<<r
    if(ids)for(let i=0;i<ids.length;i++)movingMask[group[ids[i]]]|=bit
  }
  for(let j=0;j<ix.length;j+=3){
    const a=group[ix[j]],b=group[ix[j+1]],c=group[ix[j+2]]
    const m=movingMask[a]|movingMask[b]|movingMask[c]
    if(m){fanMask[a]|=m;fanMask[b]|=m;fanMask[c]|=m}
  }

  const local=new Int32Array(fanMask.length);local.fill(-1);let groups=0
  const groupRegionMask=[]
  for(let i=0;i<local.length;i++)if(fanMask[i]){local[i]=groups++;groupRegionMask.push(fanMask[i])}
  const localMask=Int32Array.from(groupRegionMask)

  const touched=[],faces=[],fanIndex=[],output=[]
  for(let i=0;i<vertexCount;i++)if(local[group[i]]>=0){touched.push(i);output.push(local[group[i]])}
  for(let j=0;j<ix.length;j+=3){
    const a=local[group[ix[j]]],b=local[group[ix[j+1]]],c=local[group[ix[j+2]]]
    if(a<0&&b<0&&c<0)continue
    faces.push(ix[j],ix[j+1],ix[j+2]);fanIndex.push(a,b,c)
  }
  const tris=Uint32Array.from(faces),at=Int32Array.from(fanIndex),ids=Uint32Array.from(touched),belongs=Uint32Array.from(output)
  const current=new Float32Array(groups*3),rest=new Float32Array(groups*3),axis=new Float32Array(groups*4)

  // Cache exact subset plans per dirtyMask (including complete 1-ring triangle fans for every dirty group)
  const planCache=new Map()
  function getPlan(mask){
    const eff=mask&allMask
    if(planCache.has(eff))return planCache.get(eff)
    if(eff===0){
      const empty={dirtyGroups:new Uint32Array(0),dirtyTris:new Uint32Array(0),dirtyVertSlots:new Uint32Array(0),isDirtyGroup:new Uint8Array(groups)}
      planCache.set(eff,empty);return empty
    }
    const isDirtyGroup=new Uint8Array(groups),dg=[]
    for(let g=0;g<groups;g++)if(localMask[g]&eff){isDirtyGroup[g]=1;dg.push(g)}
    const dt=[]
    for(let t=0;t<tris.length;t+=3){
      const a=at[t],b=at[t+1],c=at[t+2]
      if((a>=0&&isDirtyGroup[a])||(b>=0&&isDirtyGroup[b])||(c>=0&&isDirtyGroup[c]))dt.push(t)
    }
    const dv=[]
    for(let i=0;i<ids.length;i++)if(isDirtyGroup[belongs[i]])dv.push(i)
    const plan={
      dirtyGroups:Uint32Array.from(dg),
      dirtyTris:Uint32Array.from(dt),
      dirtyVertSlots:Uint32Array.from(dv),
      isDirtyGroup
    }
    planCache.set(eff,plan)
    return plan
  }
  // Pre-warm full mask and single-region masks
  getPlan(allMask)
  for(let r=0;r<regionCount;r++)getPlan(1<<r)

  function computeFullNormals(out){
    const v=p.array;out.fill(0)
    for(let i=0;i<tris.length;i+=3){
      const a=3*tris[i],b=3*tris[i+1],c=3*tris[i+2]
      const x1=v[b]-v[a],y1=v[b+1]-v[a+1],z1=v[b+2]-v[a+2],x2=v[c]-v[a],y2=v[c+1]-v[a+1],z2=v[c+2]-v[a+2]
      const x=y1*z2-z1*y2,y=z1*x2-x1*z2,z=x1*y2-y1*x2
      for(let j=0;j<3;j++){const dst=at[i+j]*3;if(dst>=0){out[dst]+=x;out[dst+1]+=y;out[dst+2]+=z}}
    }
    for(let i=0;i<out.length;i+=3){
      const scale=1/(Math.sqrt(out[i]*out[i]+out[i+1]*out[i+1]+out[i+2]*out[i+2])||1)
      out[i]*=scale;out[i+1]*=scale;out[i+2]*=scale
    }
  }
  computeFullNormals(rest)

  let version=p.version,lastMs=0,lastDirtyTris=0,lastDirtyVerts=0,lastDirtyGroups=0,lastDirtyMask=0

  function normalizeDirtyMask(dirtyMask){
    if(dirtyMask===undefined||dirtyMask===null||dirtyMask===true)return allMask
    if(dirtyMask===false||dirtyMask===0)return 0
    if(typeof dirtyMask==='number')return dirtyMask&allMask
    if(typeof dirtyMask==='object'){
      let m=0
      if(dirtyMask.perioral)m|=1
      if(dirtyMask.midface)m|=(regionCount>=2?2:1)
      if(dirtyMask.eyes)m|=(legacyAutoSplit||regionCount>=3?4:(regionCount===2?2:1))
      return m&allMask
    }
    return allMask
  }

  function reset(){
    n.array.set(orig);n.needsUpdate=true;version=p.version
    lastDirtyTris=0;lastDirtyVerts=ids.length;lastDirtyGroups=groups;lastDirtyMask=allMask;lastMs=0
    return true
  }

  function update(dirtyMask){
    if(dirtyMask===undefined&&version===p.version)return false
    const effMask=normalizeDirtyMask(dirtyMask)
    if(effMask===0){
      lastDirtyTris=0;lastDirtyVerts=0;lastDirtyGroups=0;lastDirtyMask=0;lastMs=0
      return false
    }
    const start=performance.now()
    const plan=getPlan(effMask)
    const {dirtyGroups,dirtyTris,dirtyVertSlots,isDirtyGroup}=plan
    const v=p.array
    for(let idx=0;idx<dirtyGroups.length;idx++){
      const g=dirtyGroups[idx]*3;current[g]=0;current[g+1]=0;current[g+2]=0
    }
    for(let idx=0;idx<dirtyTris.length;idx++){
      const t=dirtyTris[idx],a=3*tris[t],b=3*tris[t+1],c=3*tris[t+2]
      const x1=v[b]-v[a],y1=v[b+1]-v[a+1],z1=v[b+2]-v[a+2],x2=v[c]-v[a],y2=v[c+1]-v[a+1],z2=v[c+2]-v[a+2]
      const x=y1*z2-z1*y2,y=z1*x2-x1*z2,z=x1*y2-y1*x2
      for(let j=0;j<3;j++){
        const fg=at[t+j]
        if(fg>=0&&isDirtyGroup[fg]){const dst=fg*3;current[dst]+=x;current[dst+1]+=y;current[dst+2]+=z}
      }
    }
    for(let idx=0;idx<dirtyGroups.length;idx++){
      const i=dirtyGroups[idx],j=i*3,k=i*4
      const scale=1/(Math.sqrt(current[j]*current[j]+current[j+1]*current[j+1]+current[j+2]*current[j+2])||1)
      const a=current[j]*scale,b=current[j+1]*scale,c=current[j+2]*scale
      current[j]=a;current[j+1]=b;current[j+2]=c
      const x=rest[j],y=rest[j+1],z=rest[j+2]
      let qx=y*c-z*b,qy=z*a-x*c,qz=x*b-y*a,qw=Math.max(0,1+x*a+y*b+z*c)
      if(qx*qx+qy*qy+qz*qz<1e-13&&qw>1.99999){
        axis[k]=0;axis[k+1]=0;axis[k+2]=0;axis[k+3]=1;continue
      }
      if(qw<1e-6&&qx*qx+qy*qy+qz*qz<1e-10){
        if(Math.abs(x)>Math.abs(z)){qx=-y;qy=x;qz=0}else{qx=0;qy=-z;qz=y}
        qw=0
      }
      const inv=1/(Math.sqrt(qx*qx+qy*qy+qz*qz+qw*qw)||1)
      axis[k]=qx*inv;axis[k+1]=qy*inv;axis[k+2]=qz*inv;axis[k+3]=qw*inv
    }
    const out=n.array
    const bL=(typeof dirtyMask==='object'&&dirtyMask!==null&&dirtyMask.blinkLeft!==undefined)?dirtyMask.blinkLeft:0
    const bR=(typeof dirtyMask==='object'&&dirtyMask!==null&&dirtyMask.blinkRight!==undefined)?dirtyMask.blinkRight:0
    const uL=baseRestUnfold+(1-baseRestUnfold)*smooth01(.08,.95,bL)
    const uR=baseRestUnfold+(1-baseRestUnfold)*smooth01(.08,.95,bR)
    const doLidRelax=lidFoldArr!==null&&(uL>1e-4||uR>1e-4)
    for(let idx=0;idx<dirtyVertSlots.length;idx++){
      const slot=dirtyVertSlots[idx],vi=ids[slot],k=vi*3,j=belongs[slot]*4
      const x=orig[k],y=orig[k+1],z=orig[k+2],a=axis[j],b=axis[j+1],c=axis[j+2],w=axis[j+3]
      const dx=2*(b*z-c*y),dy=2*(c*x-a*z),dz=2*(a*y-b*x)
      let nx=x+w*dx+b*dz-c*dy,ny=y+w*dy+c*dx-a*dz,nz=z+w*dz+a*dy-b*dx
      if(doLidRelax){
        const f2=vi*2,wUnfold=Math.min(1,(lidFoldArr[f2]*uL+lidFoldArr[f2+1]*uR)*(1/255))
        if(wUnfold>1e-4){
          const g3=belongs[slot]*3
          nx+=(current[g3]-nx)*wUnfold;ny+=(current[g3+1]-ny)*wUnfold;nz+=(current[g3+2]-nz)*wUnfold
          const invN=1/(Math.hypot(nx,ny,nz)||1);nx*=invN;ny*=invN;nz*=invN
        }
      }
      out[k]=nx;out[k+1]=ny;out[k+2]=nz
    }
    n.needsUpdate=true;version=p.version
    lastDirtyTris=dirtyTris.length;lastDirtyVerts=dirtyVertSlots.length;lastDirtyGroups=dirtyGroups.length;lastDirtyMask=effMask
    lastMs=performance.now()-start
    return true
  }

  return {
    update,
    reset,
    getStats:()=>({
      triangles:tris.length/3,
      vertices:ids.length,
      dirtyTriangles:lastDirtyTris,
      dirtyVertices:lastDirtyVerts,
      dirtyGroups:lastDirtyGroups,
      dirtyMask:lastDirtyMask,
      regionCount,
      lastMs
    })
  }
}
