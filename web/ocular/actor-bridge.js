import * as THREE from 'three'
import {createOpticalEye} from './optics.js'
import {createPhysiology} from './physiology.js'

function bindMargin(owner, side, level) {
  const mesh=owner.getObjectByName('DH_Margin_'+level+'_'+side)
  const positions=mesh?.geometry?.attributes.position, uv=mesh?.geometry?.attributes.uv
  if(!mesh?.isMesh || positions?.count!==47*4 || uv?.count!==positions.count)return null
  // Each ring has three unique vertices; its fourth vertex closes the UV seam.
  for(let r=0;r<47;r++)if(Math.abs(uv.getX(r*4)-r/46)>.0001)return null
  return {mesh,points:Array.from({length:47},()=>[0,0]),depths:new Float64Array(47),
    toHead:new THREE.Matrix4(),vertex:new THREE.Vector3(),centroid:new THREE.Vector3()}
}

function calibrateLimbus(old, optical) {
  const part=old.parts.find(p=>p.mesh.name===old.spec.meshNames.sclera)
  const base=part?.base, uv=part?.mesh.geometry.attributes.uv, c=old.spec.center
  const radius=[],depth=[]
  if(base&&uv){
    for(let i=0;i<uv.count;i++)if(Math.abs(uv.getY(i))<.00001){
      radius.push(1000*Math.hypot(base[3*i]-c[0],base[3*i+1]-c[1]))
      depth.push(1000*(base[3*i+2]-c[2]))
    }
  }
  const spec=old.spec, measured=radius.length>=3
  const r=measured?radius.reduce((a,x)=>a+x,0)/radius.length:spec.irisRadius*1000
  const z=measured?depth.reduce((a,x)=>a+x,0)/depth.length:1000*(spec.corneaFrontCenter[2]+Math.sqrt(spec.corneaFrontRadius**2-spec.irisRadius**2))
  const optics=optical.getStats(), opticalRadius=optics.geometry.limbusRadius
  const scale=r/opticalRadius,offset=z-optics.limbusZ*scale
  return {
    // A similarity transform preserves the refractive surface normals and every iris depth ratio.
    matrix:new THREE.Matrix4().makeScale(.001*scale,.001*scale,.001*scale).setPosition(0,0,.001*offset),
    scale,offset,samples:measured?radius.length:0,actorRadiusMm:r,actorDepthMm:z,
    maxJoinErrorMm:measured?Math.max(...radius.map((rr,i)=>Math.hypot(rr-r,depth[i]-z))):null,
  }
}

function sampleMargin(margin, eye, headInverse) {
  const {mesh,points,depths,centroid,vertex,toHead}=margin
  toHead.multiplyMatrices(headInverse,mesh.matrixWorld)
  for(let r=0;r<points.length;r++){
    centroid.set(0,0,0)
    for(let j=0;j<4;j++){
      mesh.getVertexPosition(r*4+j,vertex)
      centroid.addScaledVector(vertex,(j===0||j===3)?1/6:1/3)
    }
    // getVertexPosition has already applied this frame's morphs, graph-updated positions and skinning.
    centroid.applyMatrix4(toHead).multiplyScalar(1000).sub(eye.shiftHeadMm).divideScalar(eye.limbus.scale)
    points[r][0]=centroid.x;points[r][1]=centroid.y;depths[r]=centroid.z
  }
}

function posedOcclusion(eye, pose) {
  const {upper,lower}=eye
  if(!upper||!lower)return
  eye.inverse.copy(eye.local).invert()
  eye.shiftHeadMm.set(0,0,eye.limbus.offset).applyMatrix4(eye.old.rotation)
  sampleMargin(upper,eye,eye.inverse);sampleMargin(lower,eye,eye.inverse)
  // The optical shader projects onto one plane. Fit that plane to the part of both rims over the iris.
  let depth=0,totalWeight=0
  for(const margin of [upper,lower])for(let i=0;i<margin.points.length;i++){
    const w=Math.max(0,1-(margin.points[i][0]/5.8)**2)
    totalWeight+=w;depth+=w*margin.depths[i]
  }
  pose.upperLid=upper.points;pose.lowerLid=lower.points;pose.profilesArePosed=true
  if(totalWeight){pose.lidZ=depth/totalWeight;eye.lidDepth=pose.lidZ}
}

/** Adapter from the existing metre-scale skinned actor to the millimetre eye.
 * It preserves the actor's identity meshes and its learned facial channels. */
export function attachOcularModule(owner,legacy){
  if(!legacy)return null
  const system={enabled:true,lookAtCamera:true,owner,eyes:[],target:new THREE.Vector3(),worldToOwner:new THREE.Matrix4()}
  for(const old of legacy.eyes){
    const optical=createOpticalEye(THREE,{seed:7293,pigment:'brown',melanin:.90,amber:.35,quality:'medium'})
    optical.group.matrixAutoUpdate=false;owner.add(optical.group)
    const limbus=calibrateLimbus(old,optical)
    const baseProfile=points=>points?.map(p=>p.map(x=>x*1000/limbus.scale))
    optical.setOcclusion({upperLid:baseProfile(old.spec.upperLidProfile),lowerLid:baseProfile(old.spec.lowerLidProfile),lidZ:(old.spec.corneaFrontApexZ*1000+.15-limbus.offset)/limbus.scale})
    const eye={old,optical,physiology:createPhysiology({seed:672}),local:new THREE.Matrix4(),inverse:new THREE.Matrix4(),
      limbus,shiftHeadMm:new THREE.Vector3(),upper:bindMargin(owner,old.side,'Upper'),lower:bindMargin(owner,old.side,'Lower'),lidDepth:null,state:null,pupil:3.5}
    system.eyes.push(eye)
  }
  return system
}
function transform(eye){
  const o=eye.old,m=o.mesh
  eye.local.copy(m.matrixWorld).multiply(m.bindMatrixInverse).multiply(m.skeleton.bones[o.head].matrixWorld).multiply(m.skeleton.boneInverses[o.head]).multiply(m.bindMatrix).multiply(o.translation)
}
export function prepareOcularFace(system,face,names,camera,dt,{manual=false,luminance=63,pupil=0,arousal=.28,restraint=.15,cognitiveState='listening',bioframe=null}={}){
  if(!system)return null
  for(const e of system.eyes){e.old.rigidYaw=null;e.old.rigidPitch=null}
  if(!system.enabled)return null
  system.owner.updateMatrixWorld(true)
  const useBio=!manual&&!!bioframe
  const gazeWorld=useBio?bioframe.gazeTargetWorld:null
  if(useBio&&system.lookAtCamera&&Array.isArray(gazeWorld)&&gazeWorld.length>=3&&gazeWorld.every(Number.isFinite)){
    system.target.set(gazeWorld[0],gazeWorld[1],gazeWorld[2])
  }else{
    camera.getWorldPosition(system.target)
  }
  const put=(name,value)=>{const index=names.indexOf(name);if(index>=0)face[index]=THREE.MathUtils.clamp(value,0,1)}
  const blinks={blinkLeft:null,blinkRight:null,pupilMm:null}
  for(const e of system.eyes){
    transform(e)
    const side=e.old.side
    // The target and physiological drift live in a non-rotating world frame.
    // Convert the resulting ray through the current head transform each frame:
    // head motion must not incur a new visual-target acquisition latency.
    const origin=new THREE.Vector3().setFromMatrixPosition(e.local),target=system.target.clone().sub(origin).multiplyScalar(1000)
    const bioPupil=useBio&&Number.isFinite(bioframe.pupilMm)?THREE.MathUtils.clamp(bioframe.pupilMm,1.8,8.5):undefined
    const pupilOverride=pupil?4.8+2.2*pupil:bioPupil
    let bioBlink
    if(useBio){
      const upper=side==='Left'?bioframe.upperLidL:bioframe.upperLidR
      // Older direct callers can supply just a blink pulse. A per-eye trajectory owns that lid when present.
      const closure=Number.isFinite(upper)?upper:bioframe.blinkPulse
      if(Number.isFinite(closure))bioBlink=THREE.MathUtils.clamp(closure,0,1)
    }
    const blinkOverride=manual?face[names.indexOf('eyeBlink'+side)]:bioBlink
    if(useBio&&(pupilOverride!==undefined||blinkOverride!==undefined)){
      e.physiology.setOverrides({
        ...(pupilOverride!==undefined?{pupilOverride}:{}),
        ...(blinkOverride!==undefined?{blinkOverride}:{}),
      })
    }
    const s=e.physiology.step(dt,{target:target.toArray(),luminance,arousal,restraint,cognitiveState,pupilOverride,blinkOverride})
    const localDirection=new THREE.Vector3().fromArray(s.direction).transformDirection(e.inverse.copy(e.local).invert())
    const yaw=Math.atan2(localDirection.x,localDirection.z),pitch=Math.atan2(localDirection.y,Math.hypot(localDirection.x,localDirection.z))
    e.state={...s,worldYaw:s.yaw,worldPitch:s.pitch,yaw,pitch,direction:localDirection.toArray()};e.pupil=s.pupilDiameter
    if(side==='Left')blinks.blinkLeft=s.blink;else blinks.blinkRight=s.blink
    blinks.pupilMm=s.pupilDiameter
    if(!manual){
      const b=names.indexOf('eyeBlink'+side)
      if(b>=0){
        if(useBio&&bioframe.suppressFaceBlink)face[b]=0
        else face[b]=Math.max(face[b],s.blink)
      }
      if(system.lookAtCamera){
        e.old.rigidYaw=THREE.MathUtils.clamp(yaw,-.8,.8);e.old.rigidPitch=-THREE.MathUtils.clamp(pitch,-.65,.58)
        const horizontal=yaw*(side==='Left'?1:-1)
        put('eyeLookOut'+side,Math.max(0,horizontal/.34));put('eyeLookIn'+side,Math.max(0,-horizontal/.33))
        put('eyeLookUp'+side,Math.max(0,pitch/.29));put('eyeLookDown'+side,Math.max(0,-pitch/.28))
      }
    }
  }
  return blinks
}
export function updateActorOcular(system){
  if(!system)return
  system.owner.updateMatrixWorld(true);system.worldToOwner.copy(system.owner.matrixWorld).invert()
  for(const e of system.eyes){
    const old=e.old,active=system.enabled&&old.enabled!==false&&old.mesh.material===old.material
    e.optical.group.visible=active
    for(const p of old.parts)if(p.mesh!==old.parts.find(p=>p.mesh.name===old.spec.meshNames.sclera)?.mesh)p.mesh.visible=!active
    if(!active)continue
    transform(e)
    e.optical.group.matrix.copy(system.worldToOwner).multiply(e.local).multiply(old.rotation).multiply(e.limbus.matrix)
    e.optical.group.matrixWorldNeedsUpdate=true
    const pose={pupilDiameter:e.pupil,blink:old.uniforms.eyeBlink.value,gazeYaw:old.euler.y,gazePitch:-old.euler.x}
    posedOcclusion(e,pose);e.optical.setPose(pose)
  }
}
export function lightActorOcular(system,direction,power){
  if(!system)return
  system.owner.updateMatrixWorld(true)
  const center=new THREE.Vector3(),origin=new THREE.Vector3()
  for(const e of system.eyes){transform(e);center.add(origin.setFromMatrixPosition(e.local))}
  if(system.eyes.length)center.divideScalar(system.eyes.length)
  else system.owner.getWorldPosition(center)
  const position=center.clone().addScaledVector(direction.clone().normalize(),.32)
  const lights={keyPosition:position,keyTarget:center,keySize:[.11,.075],keyIntensity:power,
    fillPosition:center.clone().add(new THREE.Vector3(.25,.08,.3)),fillTarget:center,fillSize:[.12,.16],fillIntensity:.5,environmentIntensity:.42}
  for(const e of system.eyes)e.optical.setLighting(lights)
}
export function ocularActorStats(system){return system?{enabled:system.enabled,lookAtCamera:system.lookAtCamera,target:system.target.toArray(),eyes:system.eyes.map(e=>{
  const origin=new THREE.Vector3().setFromMatrixPosition(e.local),direction=new THREE.Vector3(0,0,1).transformDirection(e.local.clone().multiply(e.old.rotation)),desired=system.target.clone().sub(origin).normalize()
  const atCenter=margin=>margin?.points.reduce((a,p)=>Math.abs(p[0])<Math.abs(a[0])?p:a)?.[1]
  const {matrix,...limbus}=e.limbus
  return {side:e.old.side,pose:e.state,optics:e.optical.getStats(),origin:origin.toArray(),direction:direction.toArray(),gazeErrorDeg:THREE.MathUtils.radToDeg(direction.angleTo(desired)),
    lidProfile:{source:e.upper&&e.lower?'deformed-margin':'metadata',samples:e.upper?.points.length??0,upperCenterMm:atCenter(e.upper),lowerCenterMm:atCenter(e.lower),planeMm:e.lidDepth},limbus}
})}:null}
