import {makeIrisMaps,makePigmentLUT} from './iris-maps.js'
import {opticalVertex,opticalFragment} from './optic-shader.js'
import {makeLashShadow} from './lash-shadow.js'

export const ocularGeometry=Object.freeze({globeRadius:12,limbusRadius:5.8,frontRadius:7.8,frontQ:-.26,
  backRadius:6.8,corneaThickness:.52,chamberDepth:2.90,irisRadius:5.82,corneaIor:1.376,aqueousIor:1.336})
export function corneaSag(r, radius=7.8, q=-.26){return r*r/(radius+Math.sqrt(radius*radius-(1+q)*r*r))}
const limbusZ=Math.sqrt(12*12-5.8*5.8), apex=limbusZ+corneaSag(5.8),backApex=apex-.52
const bounded=(v,a,b)=>Math.max(a,Math.min(b,v))

function anteriorCap(THREE){
  const rings=56,radial=144,positions=[0,0,apex], normals=[0,0,1],indices=[]
  for(let i=1;i<=rings;i++){
    const r=5.8*i/rings, sag=corneaSag(r),nz=7.8-.74*sag,length=Math.hypot(r,nz)
    for(let j=0;j<radial;j++){
      const a=2*Math.PI*j/radial,x=r*Math.cos(a),y=r*Math.sin(a)
      positions.push(x,y,apex-sag);normals.push(x/length,y/length,nz/length)
      const v=1+(i-1)*radial+j, next=1+(i-1)*radial+(j+1)%radial
      if(i===1)indices.push(0,v,next)
      else indices.push(v-radial,v,next, v-radial,next,next-radial)
    }
  }
  const geom=new THREE.BufferGeometry()
  geom.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geom.setAttribute('normal',new THREE.Float32BufferAttribute(normals,3))
  geom.setIndex(indices);geom.computeBoundingSphere();return geom
}

function profile(THREE,top) {
  return Array.from({length:17},(_,i)=>{const u=(i-8)/8;return new THREE.Vector2(u*14, .64*u+(top?5.15:-3.85)*Math.pow(Math.max(0,1-u*u),.72))})
}
function replaceProfile(target,inputs) {
  if(!Array.isArray(inputs)||inputs.length<2)return
  const points=inputs.map(p=>Array.isArray(p)?p:[p.x,p.y]).filter(p=>Number.isFinite(p[0])&&Number.isFinite(p[1])).sort((a,b)=>a[0]-b[0]);if(points.length<2)return
  for(let i=0;i<target.length;i++){
    const x=points[0][0]+(points.at(-1)[0]-points[0][0])*i/(target.length-1)
    let k=1;while(k<points.length-1 && points[k][0]<x)k++
    const [a,b]=[points[k-1],points[k]],f=bounded((x-a[0])/Math.max(.00001,b[0]-a[0]),0,1)
    target[i].set(x,a[1]+f*(b[1]-a[1]))
  }
}
function vector(target,input){if(input?.isVector3)target.copy(input);else if(Array.isArray(input))target.fromArray(input);else if(input&&Number.isFinite(input.x))target.set(input.x,input.y,input.z)}
function size(target,input){if(Array.isArray(input))target.set(...input);else if(input?.isVector2)target.copy(input)}
function color(target,input){if(Array.isArray(input))target.setRGB(...input);else if(input!=null)target.set(input)}

// Each lamp is a fixed rectangle in world space. Its winding points from the
// illuminated scene back to the emitter, as expected by the reflection shader.
function lightPanel(THREE){
  const target=new THREE.Vector3(),right=new THREE.Vector3(1,0,0),up=new THREE.Vector3(0,1,0)
  const x=new THREE.Vector3(),y=new THREE.Vector3(),normal=new THREE.Vector3(),vertical=new THREE.Vector3(0,1,0)
  let explicit=false
  function orient(position,nextTarget,basis){
    if(nextTarget!==undefined){
      if(nextTarget===null)target.set(0,0,0);else vector(target,nextTarget)
      explicit=false
    }
    if(basis!==undefined){
      explicit=false
      if(basis?.right && basis?.up){
        vector(x,basis.right);vector(y,basis.up);x.normalize();y.addScaledVector(x,-x.dot(y))
        if(x.lengthSq()>.5 && y.lengthSq()>1e-10){right.copy(x);up.copy(y.normalize());explicit=true}
      }
    }
    if(explicit)return
    normal.subVectors(position,target)
    if(normal.lengthSq()<1e-12)return
    normal.normalize();right.crossVectors(vertical,normal)
    if(right.lengthSq()<1e-10)right.set(1,0,0)
    right.normalize();up.crossVectors(normal,right).normalize()
  }
  return {right,up,orient}
}

export function createOpticalEye(THREE, options={}) {
  const seed=Number.isFinite(options.seed)?options.seed:7293, maps=makeIrisMaps(THREE,seed),lut=makePigmentLUT(THREE)
  const group=new THREE.Group();group.name='Optical eye · cornea and anterior chamber'
  const V=(x=0,y=0,z=0)=>new THREE.Vector3(x,y,z), U=value=>({value})
  const key=V(-24,26,43),fill=V(29,8,32),keyBox=new THREE.Vector2(16,10),fillBox=new THREE.Vector2(17,21)
  const keyPanel=lightPanel(THREE),fillPanel=lightPanel(THREE)
  const choice=options.pigment??options.irisColor??'brown'
  const melanin=typeof choice==='number'?choice:({brown:.89,amber:.52,hazel:.46,green:.26,blue:.08}[choice]??.75),lash=makeLashShadow(THREE)
  const un={uApex:U(apex),uBackApex:U(backApex),uIrisZ:U(backApex-2.90),uPupil:U(2.15),uMelanin:U(melanin),uAmber:U(choice==='brown'?.35:.66),
    uClosure:U(0),uAmbient:U(.52),uOrthographic:U(0),uLidDepth:U(12.1),uKeyPower:U(2.3),uFillPower:U(.65),
    uSteps:U(options.quality==='low'?40:options.quality==='high'?84:60),uCamera:U(V()),uViewDirection:U(V(0,0,-1)),
    uKey:U(key.clone()),uFill:U(fill.clone()),uKeyColor:U(new THREE.Color('#fff0d7')),uFillColor:U(new THREE.Color('#dbeaff')),
    uKeyX:U(V()),uKeyY:U(V()),uFillX:U(V()),uFillY:U(V()),uEyeToHead:U(new THREE.Matrix3()),
    uKeySize:U(keyBox.clone()),uFillSize:U(fillBox.clone()),uUpper:U(profile(THREE,true)),uLower:U(profile(THREE,false)),
    uStructure:U(maps.structure),uFiber:U(maps.fibers),uPigment:U(maps.pigment),uLut:U(lut),uLashShadow:U(lash.texture),uLashBound:U(0)}
  const geom=anteriorCap(THREE),mat=new THREE.ShaderMaterial({name:'Wet corneal optics and volumetric iris',uniforms:un,
    vertexShader:opticalVertex,fragmentShader:opticalFragment,side:THREE.FrontSide,toneMapped:true})
  const mesh=new THREE.Mesh(geom,mat);mesh.name='Analytic anterior cornea';group.add(mesh)
  const inv=new THREE.Matrix4(),rotation=new THREE.Matrix4(),euler=new THREE.Euler(0,0,0,'YXZ'),cam=V(),dir=V(),scale=V()
  let yaw=0,pitch=0,draws=0,disposed=false
  function frame(light,panel,local,ux,uy,dimensions,inputSize){
    local.copy(light).applyMatrix4(inv)
    ux.copy(panel.right).transformDirection(inv);uy.copy(panel.up).transformDirection(inv)
    dimensions.copy(inputSize).multiplyScalar(1/Math.max(1e-9,scale.x))
  }
  mesh.onBeforeRender=(_renderer,_scene,camera)=>{
    draws++;inv.copy(mesh.matrixWorld).invert();scale.setFromMatrixScale(mesh.matrixWorld)
    camera.getWorldPosition(cam);camera.getWorldDirection(dir)
    un.uCamera.value.copy(cam).applyMatrix4(inv);un.uViewDirection.value.copy(dir).transformDirection(inv);un.uOrthographic.value=camera.isOrthographicCamera?1:0
    frame(key,keyPanel,un.uKey.value,un.uKeyX.value,un.uKeyY.value,un.uKeySize.value,keyBox)
    frame(fill,fillPanel,un.uFill.value,un.uFillX.value,un.uFillY.value,un.uFillSize.value,fillBox)
    un.uLashBound.value=lash.update(un.uKey.value,un.uFill.value,un.uKeySize.value,un.uFillSize.value,un.uEyeToHead.value)?1:0
  }
  function setOcclusion(p={}){
    const b=p.closure??p.blink; if(Number.isFinite(b))un.uClosure.value=p.profilesArePosed?0:bounded(b,0,1)
    if(Number.isFinite(p.gazeYaw??p.yaw))yaw=p.gazeYaw??p.yaw
    if(Number.isFinite(p.gazePitch??p.pitch))pitch=p.gazePitch??p.pitch
    rotation.makeRotationFromEuler(euler.set(-pitch,yaw,0,'YXZ'));un.uEyeToHead.value.setFromMatrix4(rotation)
    if(Array.isArray(p.lidProfile)){
      replaceProfile(un.uUpper.value,p.lidProfile.map(row=>[row.x,row.upper]));replaceProfile(un.uLower.value,p.lidProfile.map(row=>[row.x,row.lower]))
      if(p.profilesArePosed!==false)un.uClosure.value=0
    }
    if(p.upperLid)replaceProfile(un.uUpper.value,p.upperLid);if(p.lowerLid)replaceProfile(un.uLower.value,p.lowerLid)
    if(p.upperLashes!==undefined)lash.bind(p.upperLashes)
    if(Number.isFinite(p.lidZ))un.uLidDepth.value=p.lidZ
  }
  function setPose(p={}){
    if(Number.isFinite(p.pupilDiameter))un.uPupil.value=bounded(p.pupilDiameter,1.2,8.4)*.5
    setOcclusion(p)
  }
  function setLighting(p={}){
    vector(key,p.keyPosition);vector(fill,p.fillPosition);size(keyBox,p.keySize??p.keySizeMm);size(fillBox,p.fillSize??p.fillSizeMm)
    keyPanel.orient(key,p.keyTarget,p.keyBasis);fillPanel.orient(fill,p.fillTarget,p.fillBasis)
    color(un.uKeyColor.value,p.keyColor);color(un.uFillColor.value,p.fillColor)
    if(Number.isFinite(p.keyIntensity))un.uKeyPower.value=Math.max(0,p.keyIntensity)
    if(Number.isFinite(p.fillIntensity))un.uFillPower.value=Math.max(0,p.fillIntensity)
    if(Number.isFinite(p.environmentIntensity))un.uAmbient.value=Math.max(0,p.environmentIntensity)
  }
  function setAppearance(p={}){
    if(Number.isFinite(p.melanin))un.uMelanin.value=bounded(p.melanin,0,1)
    if(Number.isFinite(p.amber))un.uAmber.value=bounded(p.amber,0,1)
  }
  function getStats(){return {ready:!disposed,draws,seed,units:'mm',geometry:ocularGeometry,frontApex:apex,backApex,
    limbusZ,pupilDiameter:un.uPupil.value*2,raymarchSteps:un.uSteps.value,geometryVertices:geom.attributes.position.count,
    volume:'ellipsoidal void subtraction and suspended round tubes',spectralLut:[32,14,12],melanin:un.uMelanin.value,amber:un.uAmber.value,...maps.stats,...lash.getStats()}}
  function dispose(){if(disposed)return;disposed=true;group.remove(mesh);geom.dispose();mat.dispose();lut.dispose();lash.dispose();for(const t of [maps.structure,maps.fibers,maps.pigment])t.dispose()}
  setPose(options);setLighting(options);setAppearance(options)
  return {group,setPose,setOcclusion,setLighting,setAppearance,getStats,dispose}
}
