import * as THREE from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {createAnatomy} from './ocular/anatomy.js'
import {createLidSheetCandidate} from './ocular/lid-sheet-v5.js'
import {createOpticalEye} from './ocular/optics.js'
import {createPhysiology} from './ocular/physiology.js'
import {createEyeRenderer} from './ocular/render-pipeline.js'
import {loadSkinMaps} from './ocular/skin-maps.js'
import {loadSkinField} from './ocular/skin-field.js'
import {loadPeriocularRelief} from './ocular/periocular-relief.js'

const skinMaps=await loadSkinMaps(THREE)
skinMaps.identityField=await loadSkinField(THREE)
skinMaps.periocular=await loadPeriocularRelief(THREE)

const el=id=>document.getElementById(id),canvas=el('canvas'),stage=el('stage')
const renderer=new THREE.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance',preserveDrawingBuffer:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,1.3));renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFShadowMap
const scene=new THREE.Scene();scene.background=new THREE.Color('#343a3c')
const environment=new RoomEnvironment(),pmrem=new THREE.PMREMGenerator(renderer),env=pmrem.fromScene(environment,.04)
scene.environment=env.texture;scene.environmentIntensity=.32;environment.dispose();pmrem.dispose()
const camera=new THREE.PerspectiveCamera(33,1,1,1800),orbit=new OrbitControls(camera,canvas)
orbit.enableDamping=true;orbit.enablePan=false;orbit.minDistance=33;orbit.maxDistance=450;orbit.maxPolarAngle=2.15;orbit.minPolarAngle=.9
orbit.minAzimuthAngle=-1.05;orbit.maxAzimuthAngle=1.05
const hemi=new THREE.HemisphereLight('#e4e9e8','#716054',.7),key=new THREE.DirectionalLight('#fff0dc',2.3),fill=new THREE.DirectionalLight('#dbe9ff',.6)
key.castShadow=true;key.shadow.mapSize.set(2048,2048);Object.assign(key.shadow.camera,{left:-65,right:65,top:50,bottom:-50,near:1,far:220});key.shadow.bias=-.0001;key.shadow.normalBias=.035;key.shadow.radius=3.5
scene.add(hemi,key,key.target,fill,fill.target)
const head=new THREE.Group();scene.add(head)
const eyes=[]
const controllers=[createPhysiology({seed:672,initialLuminance:10**1.8}),createPhysiology({seed:672,initialLuminance:10**1.8})]
const settings={view:'front',gaze:'camera',luminance:10**1.8,lightAngle:-35,paused:false,photo:false,aperture:.6,manual:false,blink:0,pupil:3.4,skinDiffusion:true,skinScan:true,skinPigment:true,skinRegional:true,skinRegionalRelief:true,skinPeriocular:true}
function applySkinControls(root){
 root.traverse(o=>{const c=o.material?.userData?.skinControls;if(!c)return
   c.scan.value=settings.skinScan?1:0;c.pigment.value=settings.skinPigment ? .28 : 0
   c.regional.value=settings.skinRegional ? .45 : 0;c.regionalRelief.value=settings.skinRegionalRelief ? .7 : 0
   c.periocular.value=settings.skinScan&&settings.skinPeriocular?1:0
 })
}
function makeEye(side,offset=0){
  const holder=new THREE.Group();holder.position.x=offset;head.add(holder)
  const anatomy=createAnatomy(THREE,{seed:9217,side,skinMaps}),optics=createOpticalEye(THREE,{seed:7293,pigment:'brown',melanin:.90,amber:.35,quality:'medium'})
  const lidSheet=createLidSheetCandidate(THREE,anatomy,{deferSourceNormals:true})
  holder.add(anatomy.group);anatomy.globe.add(optics.group)
  applySkinControls(anatomy.group)
  optics.setOcclusion({upperLashes:anatomy.group.getObjectByName('Upper cilia, staggered follicles')})
  const physiology=controllers[side==='left'?0:1]
  const eye={holder,anatomy,lidSheet,optics,physiology,state:physiology.getState(),center:new THREE.Vector3(offset,0,0)}
  eyes.push(eye);applyEyePose(eye,eye.state);return eye
}
makeEye('left')
const pipeline=createEyeRenderer(renderer,scene,camera),target=new THREE.Vector3(0,0,650),pointer=new THREE.Vector2(),inverse=new THREE.Matrix4()
let headYaw=0,headPitch=0,lastTime=0,frames=0,frameMs=[],samples=0,automation=false,dirty=true,lastReadout=0,explicitTarget=null
const stateNames={latency:'转移准备',saccade:'扫视',pursuit:'追随',fixation:'注视',return:'回正'}

function illuminate(){
  const a=settings.lightAngle*Math.PI/180,level=.55+.32*Math.log10(1+settings.luminance)
  key.position.set(64*Math.sin(a),35,64*Math.cos(a));key.intensity=2.05*level;fill.position.set(35,12,40);fill.intensity=.52*level
  hemi.intensity=.60*level;scene.environmentIntensity=.25*level
  for(const eye of eyes){const lights={keyPosition:key.position,keyTarget:key.target.position,keySize:[18,12],keyColor:'#fff0dc',keyIntensity:key.intensity,fillPosition:fill.position,fillTarget:fill.target.position,fillSize:[15,20],fillIntensity:fill.intensity,environmentIntensity:.44*level};eye.optics.setLighting(lights);eye.anatomy.setLighting?.(lights)}
  el('luminance-value').value=`${settings.luminance.toFixed(settings.luminance<10?1:0)} cd/m²`;pipeline.reset();dirty=true
}
function resize(){const w=stage.clientWidth,h=stage.clientHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();pipeline.reset();dirty=true}
new ResizeObserver(resize).observe(stage)
function view(which){
  settings.view=which;settings.photo=false;el('photo').textContent='微距摄影';samples=0;headYaw=headPitch=0;head.rotation.set(0,0,0)
  if(which==='pair'&&eyes.length===1)makeEye('right',-31.5)
  eyes[0].holder.position.x=which==='pair'?31.5:0;eyes[0].center.x=eyes[0].holder.position.x
  if(eyes[1]){
    const enabled=which==='pair'
    if(enabled&&!eyes[1].holder.visible)applyEyePose(eyes[1],eyes[1].physiology.getState())
    eyes[1].holder.visible=enabled
  }
  const c={front:[0,1,86],side:[30,3,69],macro:[0,.3,42],pair:[0,2,210]}[which]
  camera.position.fromArray(c);orbit.target.set(0,0,8);orbit.update();camera.updateMatrixWorld();pipeline.reset();illuminate()
  for(const button of document.querySelectorAll('[data-view]'))button.setAttribute('aria-pressed',String(button.dataset.view===which))
  el('view-label').textContent=which==='pair'?'双眼 · 同一空间目标':which==='macro'?'虹膜 · 微距':which==='side'?'单眼 · 侧视':'单眼 · 实时'
  dirty=true
}
orbit.addEventListener('change',()=>{pipeline.reset();dirty=true})
canvas.addEventListener('pointermove',e=>{const r=canvas.getBoundingClientRect();pointer.set((e.clientX-r.left)/r.width*2-1,-((e.clientY-r.top)/r.height*2-1))})
function applyEyePose(eye,pose){
  const lidPose={blink:pose.blink,gazeYaw:pose.yaw,gazePitch:pose.pitch}
  eye.state=pose;eye.anatomy.globe.rotation.set(-pose.pitch,pose.yaw,0,'YXZ')
  eye.anatomy.setPose(lidPose);eye.lidSheet.update(lidPose)
  const profile=eye.anatomy.getLidProfile?.(17)
  eye.optics.setPose({...pose,gazeYaw:pose.yaw,gazePitch:pose.pitch,profilesArePosed:true,upperLid:profile?.map(p=>[p.x,p.upper]),lowerLid:profile?.map(p=>[p.x,p.lower])})
}
function advance(dt){
  if(settings.photo||settings.paused)return
  if(explicitTarget)target.fromArray(explicitTarget)
  else if(settings.gaze==='camera')camera.getWorldPosition(target)
  else if(settings.gaze==='pointer')target.set(pointer.x*320,pointer.y*180,650)
  else target.set(0,0,650)
  if(settings.view==='pair'){
    const wantYaw=THREE.MathUtils.clamp(Math.atan2(target.x,target.z)*.38,-.30,.30),wantPitch=THREE.MathUtils.clamp(Math.atan2(target.y,Math.hypot(target.x,target.z))*.3,-.16,.16)
    const blend=1-Math.exp(-dt/.34);headYaw+=(wantYaw-headYaw)*blend;headPitch+=(wantPitch-headPitch)*blend
    head.rotation.set(-headPitch,headYaw,0,'YXZ')
  }
  head.updateMatrixWorld(true);inverse.copy(head.matrixWorld).invert();const local=target.clone().applyMatrix4(inverse).toArray()
  for(let i=0;i<controllers.length;i++){
    const eye=eyes[i]
    const pose=controllers[i].step(dt,{target:local,eyeCenter:eye?.center.toArray()??[-31.5,0,0],luminance:settings.luminance,blinkOverride:settings.manual?settings.blink:undefined,pupilOverride:settings.manual?settings.pupil:undefined})
    if(eye?.holder.visible)applyEyePose(eye,pose)
  }
}
function render(){
  if(settings.photo&&samples>=96&&!dirty)return
  // The camera focuses on the apparent pupil/iris, not its refracted physical depth.
  const visible=eyes.filter(e=>e.holder.visible),focus=new THREE.Vector3()
  for(const eye of visible)focus.add(eye.anatomy.globe.localToWorld(new THREE.Vector3(0,0,10.074)))
  focus.multiplyScalar(1/visible.length)
  samples=pipeline.render({photo:settings.photo,aperture:settings.aperture,focusPoint:focus,maxSamples:96,skinDiffusion:settings.skinDiffusion});dirty=false;frames++
}
function readouts(now){
  if(now-lastReadout<250)return;lastReadout=now
  const s=eyes[0].state;el('pupil-value').textContent=`${s.pupilDiameter.toFixed(2)} mm`;el('motion-value').textContent=settings.paused||settings.photo?'已冻结':stateNames[s.state]??s.state
  el('status').textContent=settings.photo?`摄影积累 ${samples} / 96`:'实时眼部 · 已就绪'
  el('photo-info').textContent=settings.photo?`已积累 ${samples} 个薄透镜样本。拖动视角会重新曝光。`:'微距摄影会冻结姿态，逐帧积累景深与细节。'
  const fps=frameMs.length?1000/(frameMs.reduce((a,b)=>a+b,0)/frameMs.length):0
  el('diagnostics').textContent=`${Math.round(fps)} 帧/秒 · 几何孔径 ${s.pupilDiameter.toFixed(2)} mm · 生理模拟，不含情绪解码。`
}
function loop(now){requestAnimationFrame(loop);if(automation){lastTime=now;return}const elapsed=lastTime?(now-lastTime)/1000:1/60;lastTime=now;frameMs.push(elapsed*1000);if(frameMs.length>90)frameMs.shift();orbit.update();advance(Math.min(elapsed,.1));if(settings.photo?dirty||samples<96:!settings.paused||dirty)render();readouts(now)}
function update(values){
  Object.assign(settings,values);if('target'in values)explicitTarget=values.target
  if('view'in values)view(values.view)
  // A view change exits photography by default, but an explicit combined
  // update must still honor the caller's requested photography state.
  if('photo'in values){settings.photo=Boolean(values.photo);el('photo').textContent=settings.photo?'返回实时':'微距摄影'}
  if('luminance'in values||'lightAngle'in values)illuminate()
  if(['photo','aperture','skinDiffusion','skinScan','skinPigment','skinRegional','skinRegionalRelief','skinPeriocular'].some(k=>k in values)){pipeline.reset();samples=0}
  if(['skinScan','skinPigment','skinRegional','skinRegionalRelief','skinPeriocular'].some(k=>k in values))applySkinControls(head)
  if((settings.paused||settings.photo)&&settings.manual&&['manual','blink','pupil'].some(k=>k in values)){
    for(let i=0;i<controllers.length;i++){
      const pose=controllers[i].setOverrides({blinkOverride:settings.blink,pupilOverride:settings.pupil})
      if(eyes[i]?.holder.visible)applyEyePose(eyes[i],pose)
    }
    pipeline.reset();samples=0
  }
  dirty=true
}
el('gaze').onchange=e=>{explicitTarget=null;settings.gaze=e.target.value}
el('luminance').oninput=e=>update({luminance:10**Number(e.target.value)})
el('light-angle').oninput=e=>update({lightAngle:Number(e.target.value)})
el('manual').onchange=e=>update({manual:e.target.checked})
el('blink').oninput=e=>{update({blink:Number(e.target.value)});el('blink-value').value=`${Math.round(settings.blink*100)}%`}
el('pupil').oninput=e=>update({pupil:Number(e.target.value)})
el('aperture').oninput=e=>update({aperture:Number(e.target.value)})
el('freeze').onclick=()=>{update({paused:!settings.paused});el('freeze').textContent=settings.paused?'继续运动':'暂停运动'}
el('photo').onclick=()=>{update({photo:!settings.photo});el('photo').textContent=settings.photo?'返回实时':'微距摄影'}
el('reset').onclick=()=>location.reload()
for(const b of document.querySelectorAll('[data-view]'))b.onclick=()=>view(b.dataset.view)
window.eyeLab={ready:true,set:update,step(dt=1/60){advance(dt);render();return this.snapshot()},setAutomation(v){automation=v;lastTime=0},render,
 skinTextureInfo(){return {relief:[skinMaps.relief.image.width,skinMaps.relief.image.height],pigment:[skinMaps.pigment.image.width,skinMaps.pigment.image.height],reliefBoxes:skinMaps.reliefBoxes.map(v=>v.toArray()),regional:[skinMaps.identityField.texture.image.width,skinMaps.identityField.texture.image.height],periocular:{width:skinMaps.periocular.metadata.width,height:skinMaps.periocular.metadata.height,type:'Float32 differential field',sourceBounds:skinMaps.periocular.metadata.sourceUV}}},
 snapshot(){return {settings:{...settings},frames,photoSamples:samples,target:target.toArray(),head:{yaw:headYaw,pitch:headPitch},fps:frameMs.length?1000/(frameMs.reduce((a,b)=>a+b,0)/frameMs.length):0,eyes:eyes.filter(e=>e.holder.visible).map(e=>({pose:{...e.state},anatomy:e.anatomy.getStats(),lidSheet:e.lidSheet.getStats(),optics:e.optics.getStats()})),renderer:renderer.info.render}},
 scene,camera,eyes,renderer,pipeline}
view('front');resize();advance(1/60);render();requestAnimationFrame(loop)
