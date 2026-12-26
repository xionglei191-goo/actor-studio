import * as THREE from 'three'
import {initReactions,reactionClock,reactionDisconnected,stopReaction,sessionOptions,resetSession} from './reaction-replay.js'
import {audioOutputEpoch,audibleSeconds,observeStageTiming} from './speech-playout.js'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {loadDetailedActor,applyDetailedFace,resetDetailedFace,detailedCamera,setMicroSurface,setWireframe} from './detail-view.js'
import {updateEyeOptics,setEyeOptics,lightEyeOptics} from './eye-optics.js'
import {prepareOcularFace,updateActorOcular,lightActorOcular,ocularActorStats} from './ocular/actor-bridge.js'
import {attachActorLidBridgeV5} from './ocular/actor-lid-bridge-v5.js'
import {createLidSheetCandidate} from './ocular/lid-sheet-v5.js'

const el=id=>document.getElementById(id)
const stage=el('stage')
let canvas=el('canvas')
const stageTiming=observeStageTiming(el('ps2-video'))
function playoutTiming(audioEpoch){
  const {videoLeadMs,synthesisLeadMs,stageLeadMs}=stageTiming()
  const realtime=renderMode==='ue5-ps2'
  return {audioEpoch,videoLeadMs,synthesisLeadMs:realtime?synthesisLeadMs:0,stageLeadMs:realtime?stageLeadMs:0}
}
const scene=new THREE.Scene()
let renderer=null,backdrop=null,localRendererName=null,dirty=true
const hemisphere=new THREE.HemisphereLight(0xffefe1,0xb4c5df,2.2);scene.add(hemisphere)
const key=new THREE.DirectionalLight(0xffe6d5,2.3);key.position.set(-1.7,2.4,3);scene.add(key)
const fill=new THREE.DirectionalLight(0xd1def5,.8);fill.position.set(2,1,-2);scene.add(fill)
scene.add(key.target,fill.target)
const camera=new THREE.OrthographicCamera(-1,1,1,-1,.01,40)
const orbit=new OrbitControls(camera,canvas);orbit.enablePan=false;orbit.enableZoom=false;orbit.enableDamping=true
const loader=new GLTFLoader(), actors=new Map(), loading=new Map(), identity=new THREE.Quaternion()
let meta,active='portrait',audioContext,audioModule,take=0,live=null,desired=null, neutral={}
let detailFocus='head',detailSide=false,studioEnvironment=null
let ocularManual=false,ocularClock=0
let renderMode='threejs',ps2Client=null,ps2Token=0
let bioSocket=null,bioReconnectTimer=null,bioReconnectMs=250,latestBioFrame=null,lastBioSeqPainted=-1,lastBioViewPainted=''
const bioframeStats={connected:false,frames:0,seq:-1,stage:'listening',reconnects:0,lastTimestampMs:null}
let currentAffect=null
const currentTongue={tongueDrop:0,tongueTipUp:0,tongueBladeArch:0,tongueBackRetract:0}
const calibration=new Float32Array(51),currentFace=new Float32Array(51)
const stats={state:'loading',active:'portrait',frames:0,painted:0,samples:0,seconds:0,underruns:0,firstAudioMs:null}
window.actorStudio={stats}

function isValidBioFrame(msg){
  if(!msg||typeof msg!=='object'||Array.isArray(msg))return false
  if(msg.version!=='bioframe.v1')return false
  if(!Number.isInteger(msg.seq)||msg.seq<0)return false
  if(!Number.isFinite(msg.timestamp_ms)||msg.timestamp_ms<0)return false
  const clk=msg.clock
  if(!clk||typeof clk!=='object')return false
  if(!['listening','pre_speech','speaking','post_speech'].includes(clk.stage))return false
  if(!Number.isInteger(clk.sample_index)||clk.sample_index<0||!Number.isInteger(clk.sample_rate)||clk.sample_rate<1||typeof clk.audio_time_s!=='number'||!Number.isFinite(clk.audio_time_s)||clk.audio_time_s<0)return false
  const aff=msg.l0_affect
  if(!aff||typeof aff!=='object')return false
  for(const k of ['arousal','valence','restraint','breath_phase','breath_hz','vasodilation','sweat','tear_wetness']){
    if(!Number.isFinite(aff[k]))return false
  }
  for(const k of ['breath_volume','nasal_inhale'])if(k in aff&&(!Number.isFinite(aff[k])||aff[k]<0||aff[k]>1))return false
  const faceLen=meta?.face?.length||51
  if(!Array.isArray(msg.l2_face)||msg.l2_face.length!==faceLen)return false
  for(let i=0;i<faceLen;i++)if(!Number.isFinite(msg.l2_face[i]))return false
  const body=msg.l1_body,joints=meta?.joints
  if(!body||typeof body!=='object'||!Array.isArray(joints))return false
  for(const j of joints){
    const q=body[j]
    if(!Array.isArray(q)||q.length!==4||!q.every(Number.isFinite))return false
  }
  const org=msg.l3_organs
  if(!org||typeof org!=='object')return false
  for(const k of ['pupil_mm','upper_lid_l','upper_lid_r','lower_lid_l','lower_lid_r','blink_pulse','tear_film','bilabial_seal']){
    if(!Number.isFinite(org[k]))return false
  }
  for(const k of ['gaze_target_mm','gaze_target_world','left_eye_dir','right_eye_dir']){
    const v=org[k]
    if(!Array.isArray(v)||v.length!==3||!v.every(Number.isFinite))return false
  }
  const tng=org.tongue
  if(!tng||typeof tng!=='object')return false
  for(const k of ['tongueDrop','tongueTipUp','tongueBladeArch','tongueBackRetract']){
    if(!Number.isFinite(tng[k]))return false
  }
  return true
}

function connectBioFrame(){
  if(bioSocket&&(bioSocket.readyState===WebSocket.OPEN||bioSocket.readyState===WebSocket.CONNECTING))return
  const wsProto=location.protocol==='https:'?'wss://':'ws://'
  let ws
  try{ws=new WebSocket(wsProto+location.host+'/api/bioframe?fps=60')}catch{scheduleBioReconnect();return}
  bioSocket=ws
  ws.onopen=()=>{
    if(bioSocket!==ws)return
    bioframeStats.connected=true
    bioReconnectMs=250
  }
  ws.onmessage=ev=>{
    if(bioSocket!==ws||typeof ev.data!=='string')return
    let parsed
    try{parsed=JSON.parse(ev.data)}catch{return}
    if(!isValidBioFrame(parsed))return
    reactionClock(parsed.clock)
    latestBioFrame=parsed
    bioframeStats.frames++
    bioframeStats.seq=parsed.seq
    bioframeStats.stage=parsed.clock.stage
    bioframeStats.lastTimestampMs=parsed.timestamp_ms
  }
  ws.onerror=()=>{}
  ws.onclose=()=>{
    if(bioSocket!==ws)return
    bioSocket=null
    reactionDisconnected('动作连接中断，请重新播放')
    bioframeStats.connected=false
    scheduleBioReconnect()
  }
}

function scheduleBioReconnect(){
  if(bioReconnectTimer!==null)return
  const delay=bioReconnectMs
  bioReconnectMs=Math.min(4000,bioReconnectMs*2)
  bioReconnectTimer=setTimeout(()=>{
    bioReconnectTimer=null
    bioframeStats.reconnects++
    connectBioFrame()
  },delay)
}
function prepareLocalView(){
  if(renderer)return
  renderer=new THREE.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:'high-performance'})
  const gl=renderer.getContext(),debug=gl.getExtension('WEBGL_debug_renderer_info')
  localRendererName=debug?gl.getParameter(debug.UNMASKED_RENDERER_WEBGL):'unavailable'
  const software=/SwiftShader/i.test(localRendererName)
  renderer.setPixelRatio(software?1:Math.min(devicePixelRatio,1.7))
  renderer.setClearColor(0,0)
  if(!backdrop){
    backdrop=new THREE.TextureLoader().load('/assets/studio-plate.jpg',()=>{dirty=true})
    backdrop.colorSpace=THREE.SRGBColorSpace
  }
  if(desired===null)desired=software||el('detailed').disabled?'portrait':'detail'
  setLocalEnvironment()
}
function setLocalEnvironment(){
  const detailed=active==='detail'
  scene.background=detailed?new THREE.Color(0x393e43):backdrop
  if(detailed&&!studioEnvironment){
    const generator=new THREE.PMREMGenerator(renderer),room=new RoomEnvironment()
    studioEnvironment=generator.fromScene(room,.04)
    room.dispose();generator.dispose()
  }
  scene.environment=detailed?studioEnvironment.texture:null;scene.environmentIntensity=.35
  renderer.toneMapping=detailed?THREE.ACESFilmicToneMapping:THREE.NoToneMapping
  renderer.toneMappingExposure=1
}
function releaseLocalView(){
  if(!renderer)return
  scene.environment=null
  studioEnvironment?.dispose();studioEnvironment=null
  renderer.forceContextLoss()
  renderer.dispose();renderer=null;localRendererName=null
  // A lost canvas can keep returning the same dead context. Keep the camera
  // and CPU-side actor, then give a later local view its own fresh canvas.
  const next=canvas.cloneNode(false)
  orbit.disconnect();canvas.replaceWith(next);canvas=next;orbit.connect(canvas)
}
function shapeCamera(){
  if(!renderer||renderMode!=='threejs')return
  dirty=true
  const w=stage.clientWidth,h=stage.clientHeight,aspect=w/h
  const plateAspect=1.5
  backdrop.repeat.set(Math.min(1,aspect/plateAspect),Math.min(1,plateAspect/aspect))
  backdrop.offset.set((1-backdrop.repeat.x)/2,(1-backdrop.repeat.y)/2)
  renderer.setSize(w,h,false)
  const detail=actors.get('detail')?.detail
  const span=active==='detail'&&detail?detailedCamera(detail,detailFocus,aspect).span:
    active==='portrait'?Math.max(2.01,1.85/aspect):Math.max(.89,.72/aspect)
  camera.left=-span*aspect/2;camera.right=span*aspect/2;camera.top=span/2;camera.bottom=-span/2
  camera.updateProjectionMatrix()
}
new ResizeObserver(shapeCamera).observe(stage)
function resetView(){
  if(!renderer)return
  const close=active==='portrait'
  const detailed=active==='detail',detail=actors.get('detail')?.detail
  const center=detailed&&detail?detailedCamera(detail,detailFocus,stage.clientWidth/stage.clientHeight).target:
    close?new THREE.Vector3(0,0,-.07):new THREE.Vector3(0,1.22,0)
  camera.position.copy(center).add(detailed&&detailSide?new THREE.Vector3(1.7,.03,2.5):new THREE.Vector3(0,0,3))
  orbit.target.copy(center);orbit.enabled=!close;orbit.enableZoom=detailed;orbit.minZoom=.65;orbit.maxZoom=2.5
  orbit.minAzimuthAngle=-1.4;orbit.maxAzimuthAngle=1.4
  orbit.minPolarAngle=detailed?1.1:1.32;orbit.maxPolarAngle=detailed?1.95:1.75
  camera.zoom=1;orbit.update();shapeCamera()
  setLocalEnvironment()
  hemisphere.intensity=detailed?.65:2.2
  key.intensity=detailed?2.5:2.3;fill.intensity=detailed?.6:.8
  if(detailed){
    key.target.position.copy(center);fill.target.position.copy(center)
    key.position.copy(center).add(new THREE.Vector3(-.6,.45,.9))
    fill.position.copy(center).add(new THREE.Vector3(.8,.1,.4))
    el('detail-light').value=-.6
    lightEyeOptics(detail?.optics,new THREE.Vector3(-.6,.45,.9),key.intensity)
    lightActorOcular(detail?.ocular,new THREE.Vector3(-.6,.45,.9),key.intensity)
  }else{
    key.target.position.set(0,0,0);fill.target.position.set(0,0,0)
    key.position.set(-1.7,2.4,3);fill.position.set(2,1,-2)
  }
  el('closeup').setAttribute('aria-pressed',String(close));el('wide').setAttribute('aria-pressed',String(active==='full'))
  el('detailed').setAttribute('aria-pressed',String(detailed))
  el('detail-cameras').hidden=!detailed;el('detail-inspector').hidden=!detailed
  for(const button of document.querySelectorAll('[data-focus]'))button.setAttribute('aria-pressed',String(button.dataset.focus===detailFocus))
  el('detail-angle').setAttribute('aria-pressed',String(detailSide))
  dirty=true
}
async function actor(which){
  prepareLocalView()
  desired=which
  if(!loading.has(which)){
    const files={portrait:'portrait-bust.glb',full:'reference-actor.glb',detail:'detailed-actor.glb'}
    loading.set(which,loader.loadAsync('/assets/'+files[which]).then(async gltf=>{
      const group=gltf.scene,bones=new Map(),surfaces=[],tongueRigs=[]
      group.updateMatrixWorld(true)
      group.traverse(o=>{
        if(o.isBone){
          const name=o.name.replace(/^mixamorig[_:]?/i,'')
          bones.set(name,{node:o,rest:o.quaternion.clone(),world:o.getWorldQuaternion(new THREE.Quaternion()),
                          correction:new THREE.Quaternion(),parentCorrection:new THREE.Quaternion()})
        }
        if(o.isMesh&&o.morphTargetDictionary)surfaces.push({o,indices:meta.face.map(n=>o.morphTargetDictionary[n]??-1)})
        if(o.isMesh&&(o.name==='DH_Tongue'||o.name==='tongue-tongue01')){
          const source=o.geometry.attributes.position,basePos=new Float32Array(source.count*3)
          for(let i=0;i<source.count;i++){
            basePos[i*3]=source.getX(i)
            basePos[i*3+1]=source.getY(i)
            basePos[i*3+2]=source.getZ(i)
          }
          // The full actor interleaves positions with skin weights in the same buffer.
          const posAttr=new THREE.BufferAttribute(basePos.slice(),3).setUsage(THREE.DynamicDrawUsage)
          o.geometry.setAttribute('position',posAttr)
          const {min,max}=new THREE.Box3().setFromBufferAttribute(posAttr)
          const length=max.z-min.z
          if(length>0)tongueRigs.push({mesh:o,dict:o.morphTargetDictionary||{},posAttr,
            basePos,rootZ:min.z,length,lastKey:''})
        }
        if(o.isMesh)o.frustumCulled=false
      })
      if(which==='full'||which==='detail'){
        // SMPL-X is trained in a T bind pose. Calibrate the fitted MPFB A bind pose from joint centers.
        for(const side of ['Left','Right']){
          let inherited=new THREE.Quaternion()
          for(const [name,child] of [['Arm','ForeArm'],['ForeArm','Hand']]){
            const bone=bones.get(side+name),end=bones.get(side+child)
            if(!bone||!end)continue
            const dir=end.node.getWorldPosition(new THREE.Vector3()).sub(bone.node.getWorldPosition(new THREE.Vector3()))
            const sign=side==='Left'?1:-1
            bone.parentCorrection.copy(inherited)
            bone.correction.setFromAxisAngle(new THREE.Vector3(0,0,1),-sign*Math.atan2(dir.y,sign*dir.x))
            inherited=bone.correction
          }
          for(const [name,bone] of bones)if(name.startsWith(side+'Hand')){
            bone.correction.copy(inherited);bone.parentCorrection.copy(inherited)
          }
        }
      }
      const detail=which==='detail'?await loadDetailedActor(group):null
      if(detail){
        detail.eyelids=await attachActorLidBridgeV5(group,detail.ocular,{sheetFactory:createLidSheetCandidate,solver:'cached',enabled:el('detail-eyelids').checked})
      }
      group.visible=false;scene.add(group)
      actors.set(which,{group,bones,surfaces,tongueRigs,detail})
      if(detail){
        setEyeOptics(detail.optics,el('detail-optics').checked)
        el('detail-optics').disabled=!detail.optics
        detail.graphEnabled=el('detail-graph').checked
        setMicroSurface(detail,el('detail-pores').checked)
        setWireframe(detail,el('detail-wire').checked)
        el('detail-graph').disabled=!detail.graph
        el('detail-info').textContent=detail.graph?'局部图形变已载入。拖动人物可转动视角，滚轮可放大。':
          '几何与材质已载入。局部图形变载入失败，'+detail.graphError
      }
    }).catch(e=>{loading.delete(which);throw e}))
  }
  await loading.get(which)
  if(which!==desired)return
  active=which;stats.active=active;for(const [k,a] of actors)a.group.visible=k===which
  resetView();pose(null)
}
function applyTongueRig(a,t){
  const tipUp=THREE.MathUtils.clamp(t?.tongueTipUp??0,0,1)
  const bladeArch=THREE.MathUtils.clamp(t?.tongueBladeArch??0,0,1)
  const backRetract=THREE.MathUtils.clamp(t?.tongueBackRetract??0,0,1)
  const drop=THREE.MathUtils.clamp(t?.tongueDrop??0,0,1)
  for(const tr of a?.tongueRigs||[]){
    if(tr.dict.tongueTipUp!==undefined)tr.mesh.morphTargetInfluences[tr.dict.tongueTipUp]=tipUp
    if(tr.dict.tongueProtrude!==undefined)tr.mesh.morphTargetInfluences[tr.dict.tongueProtrude]=0
    if(tr.dict.tongueOut!==undefined)tr.mesh.morphTargetInfluences[tr.dict.tongueOut]=0
    const key=`${tipUp.toFixed(4)},${drop.toFixed(4)},${bladeArch.toFixed(4)},${backRetract.toFixed(4)}`
    if(key!==tr.lastKey){
      tr.lastKey=key
      const arr=tr.posAttr.array,base=tr.basePos
      for(let i=0;i<tr.posAttr.count;i++){
        const bz=base[3*i+2]
        const s=THREE.MathUtils.clamp((bz-tr.rootZ)/tr.length,0,1)
        const free=s*s*(3-2*s)
        const arch=6.75*s*s*(1-s)
        const tip=tr.dict.tongueTipUp===undefined?tipUp*s**4:0
        arr[3*i+1]=base[3*i+1]+tr.length*(.08*tip+.07*bladeArch*arch-.07*drop*free)
        arr[3*i+2]=bz-tr.length*.085*backRetract*free
      }
      tr.posAttr.needsUpdate=true
      tr.mesh.geometry.computeVertexNormals()
    }
  }
}
const qa=new THREE.Quaternion(), qb=new THREE.Quaternion(), q=new THREE.Quaternion(), inv=new THREE.Quaternion()
function pose(frame){
  const a=actors.get(active)
  if(!a)return
  dirty=true
  const first=frame?.a, second=frame?.b, t=frame?.t||0
  const bf=(!ocularManual&&frame?.bioframe)?frame.bioframe:null
  if(frame?.faceA){
    for(let k=0;k<51;k++)currentFace[k]=THREE.MathUtils.lerp(frame.faceA[k],frame.faceB[k],frame.faceT)
  }else if(first){
    for(let k=0;k<51;k++)currentFace[k]=THREE.MathUtils.clamp(first[k]*(1-t)+second[k]*t,0,1)
  }else if(bf){
    for(let k=0;k<51;k++)currentFace[k]=THREE.MathUtils.clamp(bf.l2_face[k],0,1)
  }else{
    for(let k=0;k<51;k++)currentFace[k]=active==='detail'?calibration[k]:0
  }
  if(frame?.tongueA&&frame?.tongueB){
    const blend=frame.tongueT??t
    currentTongue.tongueTipUp=THREE.MathUtils.lerp(frame.tongueA[0],frame.tongueB[0],blend)
    currentTongue.tongueBladeArch=THREE.MathUtils.lerp(frame.tongueA[1],frame.tongueB[1],blend)
    currentTongue.tongueBackRetract=THREE.MathUtils.lerp(frame.tongueA[2],frame.tongueB[2],blend)
    currentTongue.tongueDrop=THREE.MathUtils.lerp(frame.tongueA[3],frame.tongueB[3],blend)
  }else if(bf?.l3_organs?.tongue){
    const bt=bf.l3_organs.tongue
    currentTongue.tongueDrop=THREE.MathUtils.clamp(bt.tongueDrop,0,1)
    currentTongue.tongueTipUp=THREE.MathUtils.clamp(bt.tongueTipUp,0,1)
    currentTongue.tongueBladeArch=THREE.MathUtils.clamp(bt.tongueBladeArch,0,1)
    currentTongue.tongueBackRetract=THREE.MathUtils.clamp(bt.tongueBackRetract,0,1)
  }else{
    currentTongue.tongueDrop=0;currentTongue.tongueTipUp=0;currentTongue.tongueBladeArch=0;currentTongue.tongueBackRetract=0
  }
  if(bf?.l0_affect)currentAffect=bf.l0_affect
  meta.joints.forEach((name,index)=>{
    const b=a.bones.get(name);if(!b)return
    const offset=51+4*index,rest=neutral[name]||[0,0,0,1]
    if(first){qa.fromArray(first,offset);qb.fromArray(second,offset);q.slerpQuaternions(qa,qb,t)}
    else if(bf?.l1_body?.[name])q.fromArray(bf.l1_body[name])
    else q.fromArray(active==='portrait'?[0,0,0,1]:rest)
    if(active==='portrait'&&(first||bf)){
      q.multiply(inv.fromArray(rest).invert())
      q.slerp(identity,name==='Head'?.25:name.includes('Arm')?.80:.68)
    }
    if(active==='detail'&&['Head','Spine','Spine1','Spine2'].includes(name)){
      if(first||bf)q.multiply(inv.fromArray(rest).invert())
      else q.identity()
    }
    if(active!=='portrait')q.premultiply(inv.copy(b.parentCorrection).invert()).multiply(b.correction)
    const local=inv.copy(b.world).invert().multiply(q).multiply(b.world)
    b.node.quaternion.copy(b.rest).multiply(local).normalize()
  })
  const plan=live?.plan
  const arousal=bf?.l0_affect?.arousal??(plan?plan.arousal:.28),restraint=bf?.l0_affect?.restraint??(plan?plan.restraint:.15)
  const jawVal=currentFace[meta.face.indexOf('jawOpen')]||0
  let cognitiveState='listening'
  if(ocularManual)cognitiveState='neutral'
  else if(bf?.clock?.stage==='pre_speech')cognitiveState='neutral'
  else if(bf?.clock?.stage==='post_speech')cognitiveState='yielding'
  else if(bf?.clock?.stage==='listening'&&!first)cognitiveState='listening'
  else if(first||bf?.clock?.stage==='speaking'){
    cognitiveState=jawVal>.26?'emphasizing':(jawVal<.045&&restraint>.45)?'thinking':'speaking'
  }
  const bfOrgans=bf?.l3_organs||null
  let ocularResult=null,suppressBlink=false
  if(active==='detail'){
    suppressBlink=!!(bfOrgans&&(a.detail.eyelids?.getStats?.().displayed||a.detail.ocular?.enabled))
    const bioOcular=bfOrgans?{
      pupilMm:bfOrgans.pupil_mm,
      gazeTargetWorld:bfOrgans.gaze_target_world,
      leftEyeDir:bfOrgans.left_eye_dir,
      rightEyeDir:bfOrgans.right_eye_dir,
      upperLidL:bfOrgans.upper_lid_l,
      upperLidR:bfOrgans.upper_lid_r,
      lowerLidL:bfOrgans.lower_lid_l,
      lowerLidR:bfOrgans.lower_lid_r,
      blinkPulse:bfOrgans.blink_pulse,
      tearFilm:bfOrgans.tear_film,
      suppressFaceBlink:suppressBlink,
    }:null
    ocularResult=prepareOcularFace(a.detail.ocular,currentFace,meta.face,camera,frame?.dt||1/60,{manual:ocularManual,pupil:Number(el('detail-pupil').value),arousal,restraint,cognitiveState,bioframe:bioOcular})
    if(suppressBlink){
      const bL=meta.face.indexOf('eyeBlinkLeft'),bR=meta.face.indexOf('eyeBlinkRight')
      if(bL>=0)currentFace[bL]=0
      if(bR>=0)currentFace[bR]=0
    }
  }
  for(const {o,indices} of a.surfaces)indices.forEach((slot,k)=>{
    if(slot!==-1)o.morphTargetInfluences[slot]=currentFace[k]
  })
  applyTongueRig(a,currentTongue)
  if(active==='detail'){
    applyDetailedFace(a.detail,currentFace,frame?.dt||1/30,frame?.bioframe)
    const opticOpts=bfOrgans?{
      blinkLeft:ocularResult?.blinkLeft??bfOrgans.upper_lid_l,
      blinkRight:ocularResult?.blinkRight??bfOrgans.upper_lid_r,
      pupilMm:bfOrgans.pupil_mm,
    }:{}
    updateEyeOptics(a.detail.optics,currentFace,meta.face,Number(el('detail-pupil').value),opticOpts)
    updateActorOcular(a.detail.ocular)
    a.detail.eyelids?.update()
    stats.detailGraph=a.detail.graph?.stats||null
  }
}
function unpack(s,Ctor){
  const bytes=Uint8Array.from(atob(s),c=>c.charCodeAt(0))
  return new Ctor(bytes.buffer)
}
function displayTime(seconds){
  const m=Math.floor(seconds/60),s=(seconds%60).toFixed(1).padStart(4,'0')
  el('clock').textContent=String(m).padStart(2,'0')+':'+s
}
let autoReplyId=null
function stop(message='已停止',playedOut=false,keepMic=false){
  autoReplyId=null
  if(!keepMic)stopReaction()
  take++
  if(live){
    clearTimeout(live.finishTimer)
    if(live.worker){
      if(playedOut)live.worker.postMessage({playbackFinished:true})
      else{
        const worker=live.worker
        worker.postMessage({stop:true})
        setTimeout(()=>worker.terminate(),1000)
      }
    }
    if(live.node){
      live.node.port.onmessage=null
      if(!playedOut)live.node.port.postMessage({stop:true})
      live.node.disconnect()
    }
  }
  live=null;stats.state='idle';el('play').disabled=false;el('stop').disabled=true
  calibration.fill(0);el('detail-blink').value=0;el('detail-jaw').value=0
  ocularManual=false
  el('detail-gaze-x').value=0;el('detail-gaze-y').value=0;el('detail-pupil').value=0
  el('detail-blink').disabled=false;el('detail-jaw').disabled=false
  el('detail-gaze-x').disabled=false;el('detail-gaze-y').disabled=false;el('detail-pupil').disabled=false
  resetDetailedFace(actors.get('detail')?.detail)
  el('status').textContent=message;pose(null)
}
function problem(err){stop('表演中断');el('feedback').textContent=err.message||String(err)}
async function prepareOutput(){
  if(!audioContext)audioContext=new AudioContext()
  audioModule??=audioContext.audioWorklet.addModule('/web/audio-worklet.js?v=20261220-clock').catch(err=>{audioModule=null;throw err})
  await Promise.all([audioModule,audioContext.resume()])
}
async function play(reply=null,played=null){
  if(!meta)return
  if(!reply&&!el('line').value.trim()){el('line').focus();return}
  stop('已停止',false,!!reply)
  autoReplyId=reply?.utterance_id??null
  const id=take,start=performance.now()
  el('feedback').textContent='';el('stop').disabled=false;el('play').disabled=true
  el('status').textContent='正在合成语音'
  displayTime(0);el('progress').value=0
  Object.assign(stats,{state:'starting',frames:0,painted:0,samples:0,seconds:0,underruns:0,firstAudioMs:null,stream:null,gaps:[]})
  await prepareOutput()
  if(id!==take)return
  const node=new AudioWorkletNode(audioContext,'speech-clock',{numberOfInputs:0,numberOfOutputs:1,outputChannelCount:[1],processorOptions:{synchronized:true}})
  node.connect(audioContext.destination)
  const run=live={node,utterance:autoReplyId??crypto.randomUUID(),worker:null,frames:[],faces60:[],tongues:[],tongues60:[],bioframes:[],clock:0,samples:0,rate:24000,ended:false,history:[],nextTiming:0}
  el('detail-blink').disabled=true;el('detail-jaw').disabled=true
  el('detail-gaze-x').disabled=true;el('detail-gaze-y').disabled=true;el('detail-pupil').disabled=true
  node.port.onmessage=({data})=>{
    if(id!==take)return
    run.clock=data.seconds;stats.seconds=data.seconds;stats.underruns=data.underruns
    run.history.push({time:data.renderTime,seconds:data.seconds})
    if(run.history.length>180)run.history.shift()
    if(data.seconds>0&&stats.firstAudioMs===null){stats.firstAudioMs=performance.now()-start;stats.state='playing';el('status').textContent='正在表演'}
    if(data.finished){
      stats.gaps=data.gaps
      const untilAudible=audioOutputEpoch(audioContext)+1000*data.renderTime-performance.timeOrigin-performance.now()
      run.finishTimer=setTimeout(()=>{
        if(id!==take)return
        displayTime(data.seconds);el('progress').value=1
        const ms=stats.firstAudioMs;stop('播放完成',true,!!reply);stats.state='done'
        played?.()
        el('feedback').textContent='播放 '+data.seconds.toFixed(1)+' 秒'+(ms===null?'':' · 首次出声 '+(ms/1000).toFixed(2)+' 秒')
      },Math.max(0,untilAudible))
    }
  }
  function onPacket(p){
    if(id!==take)return
    if(p.type==='error'){problem(Error(p.message));return}
    if(p.type==='plan'&&p.plan){
      run.plan=p.plan;stats.plan=p.plan
      if(p.plan.affect_keys?.length>1){
        const choices=Object.values(meta.primary_affects)
        const labels=p.plan.affect_keys.map(([,a])=>{
          const peak=Math.max(...a.slice(0,8)), i=a.indexOf(peak)
          return peak===0?'中性':choices.find(c=>c.affect[i]>0)?.label??'过渡'
        })
        el('feedback').textContent=labels.filter((v,i)=>v!==labels[i-1]).join(' → ')
      }else if(p.plan.objective)el('feedback').textContent='行动目标 · '+p.plan.objective
      return
    }
    if(p.type==='chunk'){
      if(p.frame!==run.frames.length||p.sample!==run.samples){problem(Error('接收的音频或动作帧不连续'));return}
      const track=p.decoded?new Float32Array(p.decoded):unpack(p.motion,Float32Array),stride=51+meta.joints.length*4
      if(track.length!==p.count*stride){problem(Error('动作通道数量异常'));return}
      const tvals=p.decodedTongue?new Float32Array(p.decodedTongue):p.tongue?unpack(p.tongue,Float32Array):null
      const native=p.decodedFace60?new Float32Array(p.decodedFace60):p.face60?unpack(p.face60,Float32Array):null
      const tongue60=p.decodedTongue60?new Float32Array(p.decodedTongue60):p.tongue60?unpack(p.tongue60,Float32Array):null
      if(tongue60){
        if(tongue60.length!==p.count*2*4){problem(Error('舌位子帧数量异常'));return}
        for(let i=0;i<p.count*2;i++)run.tongues60.push(tongue60.subarray(i*4,(i+1)*4))
      }
      if(native){
        if(native.length!==p.count*2*51){problem(Error('面部子帧数量异常'));return}
        for(let i=0;i<p.count*2;i++)run.faces60.push(native.subarray(i*51,(i+1)*51))
      }
      const bfs=Array.isArray(p.bioframe)?p.bioframe:null
      for(let i=0;i<p.count;i++){
        run.frames.push(track.subarray(i*stride,(i+1)*stride))
        run.tongues.push(tvals&&tvals.length>=4*(i+1)?tvals.subarray(i*4,(i+1)*4):null)
        run.bioframes.push(bfs&&bfs[i]&&isValidBioFrame(bfs[i])?bfs[i]:null)
      }
      if(p.decoded){run.samples+=p.samples}
      else{
        const pcm=unpack(p.pcm,Int16Array);run.samples+=pcm.length
        node.port.postMessage({rate:p.rate,pcm:pcm.buffer},[pcm.buffer])
      }
      run.rate=p.rate;stats.samples=run.samples;stats.frames=run.frames.length
    }else if(p.type==='end'){
      if(p.arrivals)stats.stream={bufferDebtMs:p.bufferDebtMs,arrivals:p.arrivals}
      run.ended=true;if(!run.worker)node.port.postMessage({end:true})
    }
  }
  const channel=new MessageChannel()
  node.port.postMessage({streamPort:channel.port1},[channel.port1])
  const worker=run.worker=new Worker('/web/speech-worker.js?v=20261220-clock')
  worker.onmessage=e=>onPacket(e.data)
  worker.onerror=()=>{if(id===take)problem(Error('语音接收线程发生异常'))}
  const style=el('expression-style').value
  const choice=style.startsWith('affect:') ? meta.primary_affects[style.slice(7)] : null
  // Unreal receives the same performance on its audio-clocked BioFrame stream.
  const mirrorFrames=renderMode==='threejs'||!bioframeStats.connected
  worker.postMessage({speaker:channel.port2,url:(location.protocol==='https:'?'wss://':'ws://')+location.host+'/api/perform',
    timing:playoutTiming(audioOutputEpoch(audioContext)),
    request:{...(choice ? {affect:choice.affect} : {expression_style:style}),
      ...(reply?.session??sessionOptions()),
      ...(reply?{auto_reply:true}:{}),
      expression_profile:reply?'coordinated':meta.continuous_expression && el('continuous-expression').checked
        ? (el('coordinated-expression').checked?'coordinated':'continuous') : 'classic',
      expressivity:el('expressivity').value,text:reply?.text??el('line').value,history:reply?.history??el('history').value,
      model:el('model').value,seed:reply?.seed??Number(el('seed').value),utterance_id:run.utterance,
      include_bioframe:mirrorFrames,playback_clock:'browser-audio'}},[channel.port2])
}
function draw(){
  const ocularNow=performance.now(),ocularDt=Math.min(.1,(ocularNow-ocularClock)/1000||1/60);ocularClock=ocularNow
  let sec=0
  if(live){
    const epoch=audioOutputEpoch(audioContext)
    sec=audibleSeconds(live.history,(performance.timeOrigin+ocularNow-epoch)/1000)
    if(live.worker&&ocularNow>=live.nextTiming){
      live.worker.postMessage({timing:playoutTiming(epoch)})
      live.nextTiming=ocularNow+160
    }
  }
  if(renderMode==='threejs'&&renderer){
    if(live&&live.frames.length&&sec>0){
      const f=sec*30,i=Math.min(live.frames.length-1,Math.floor(f)),iNext=Math.min(live.frames.length-1,i+1)
      // Present intermediate body rotations on both speech models, on the audible clock.
      const interval=Math.floor(sec*60)
      if(live.lastPaint!==interval||live.lastView!==active){
        const dt=live.lastPoseTime===undefined?1/30:Math.max(1/120,Math.min(.1,sec-live.lastPoseTime))
        const bf=live.bioframes[i]||(bioframeStats.connected?latestBioFrame:null)
        const nativePos=Math.min(2*f,live.faces60.length-1),left=Math.floor(nativePos)
        const faceA=live.faces60[left],faceB=live.faces60[Math.min(left+1,live.faces60.length-1)]
        const tonguePos=Math.min(2*f,live.tongues60.length-1),ti=Math.floor(tonguePos)
        pose({faceA,faceB,faceT:nativePos-left,a:live.frames[i],b:live.frames[iNext],t:f-Math.floor(f),
          tongueA:live.tongues60[ti]??live.tongues[i],tongueB:live.tongues60[Math.min(ti+1,live.tongues60.length-1)]??live.tongues[iNext],
          tongueT:ti>=0?tonguePos-ti:undefined,bioframe:bf,dt})
        live.lastPoseTime=sec
        live.lastPaint=interval;live.lastView=active
        if(sec>0)stats.painted++
      }
      displayTime(sec);el('progress').value=live.ended?sec/(live.samples/live.rate):0
    }else if(!ocularManual&&latestBioFrame&&(!live||latestBioFrame.clock.stage==='listening'||
        (latestBioFrame.clock.stage==='pre_speech'&&latestBioFrame.clock.utterance_id===live.utterance))&&
        (active==='detail'||latestBioFrame.seq!==lastBioSeqPainted||active!==lastBioViewPainted)){
      pose({bioframe:latestBioFrame,dt:ocularDt})
      lastBioSeqPainted=latestBioFrame.seq;lastBioViewPainted=active
    }else if(active==='detail'&&(!live||!live.frames.length)&&actors.get('detail')?.detail?.ocular?.enabled){
      pose({dt:ocularDt})
    }
    if(orbit.enabled&&orbit.update())dirty=true
    if(dirty){
      const started=performance.now()
      renderer.render(scene,camera);dirty=false
      stats.renderMs=performance.now()-started
      stats.triangles=renderer.info.render.triangles
      stats.active=active
    }
  }else if(live){
    displayTime(sec);el('progress').value=live.ended&&live.samples?sec*live.rate/live.samples:0
  }
  requestAnimationFrame(draw)
}
el('play').onclick=()=>play().catch(problem)
el('stop').onclick=()=>stop();el('closeup').onclick=()=>actor('portrait').catch(problem)
el('wide').onclick=()=>actor('full').catch(problem)
el('detailed').onclick=()=>actor('detail').catch(problem)
function focusDetail(focus){
  detailFocus=focus;resetView()
}
for(const button of document.querySelectorAll('[data-focus]'))button.onclick=()=>focusDetail(button.dataset.focus)
el('detail-angle').onclick=()=>{detailSide=!detailSide;resetView()}
el('detail-pores').onchange=()=>{const detail=actors.get('detail')?.detail;setMicroSurface(detail,el('detail-pores').checked);detail?.eyelids?.syncAppearance();dirty=true}
el('detail-wire').onchange=()=>{const detail=actors.get('detail')?.detail;setWireframe(detail,el('detail-wire').checked);detail?.eyelids?.syncAppearance();dirty=true}
el('detail-optics').onchange=()=>{const detail=actors.get('detail')?.detail;setEyeOptics(detail?.optics,el('detail-optics').checked);updateActorOcular(detail?.ocular);detail?.eyelids?.update();dirty=true}
el('detail-ocular').onchange=()=>{const detail=actors.get('detail')?.detail;if(detail?.ocular)detail.ocular.enabled=el('detail-ocular').checked;pose(null);updateActorOcular(detail?.ocular);detail?.eyelids?.update();dirty=true}
el('detail-eyelids').onchange=()=>{const detail=actors.get('detail')?.detail;detail?.eyelids?.setEnabled(el('detail-eyelids').checked);pose(null);dirty=true}
el('detail-eye-contact').onchange=()=>{const detail=actors.get('detail')?.detail;if(detail?.ocular)detail.ocular.lookAtCamera=el('detail-eye-contact').checked;ocularManual=false;pose(null)}
el('detail-light').oninput=()=>{
  const angle=Number(el('detail-light').value),detail=actors.get('detail')?.detail
  const center=detail?detailedCamera(detail,detailFocus,1).target:new THREE.Vector3()
  const direction=new THREE.Vector3(Math.sin(angle),.4,Math.cos(angle)).normalize()
  key.position.copy(center).add(direction);key.target.position.copy(center)
  lightEyeOptics(detail?.optics,direction,key.intensity);dirty=true
  lightActorOcular(detail?.ocular,direction,key.intensity)
}
el('detail-graph').onchange=()=>{
  const detail=actors.get('detail')?.detail
  if(detail)detail.graphEnabled=el('detail-graph').checked
  if(!live)pose(null)
}
function calibrate(){
  if(live||!meta)return
  ocularManual=true
  calibration.fill(0)
  for(const name of ['eyeBlinkLeft','eyeBlinkRight'])calibration[meta.face.indexOf(name)]=Number(el('detail-blink').value)
  calibration[meta.face.indexOf('jawOpen')]=Number(el('detail-jaw').value)
  const x=Number(el('detail-gaze-x').value),y=Number(el('detail-gaze-y').value)
  for(const side of ['Left','Right']){
    const horizontal=x*(side==='Left'?1:-1)
    calibration[meta.face.indexOf('eyeLook'+(horizontal>=0?'Out':'In')+side)]=Math.abs(horizontal)
    calibration[meta.face.indexOf('eyeLook'+(y>=0?'Up':'Down')+side)]=Math.abs(y)
  }
  pose(null)
}
el('detail-blink').oninput=calibrate;el('detail-jaw').oninput=calibrate
el('detail-gaze-x').oninput=calibrate;el('detail-gaze-y').oninput=calibrate;el('detail-pupil').oninput=calibrate
el('detail-reset').onclick=()=>{stop();resetView()}
window.actorStudio.selectActor=actor
window.actorStudio.focus=focusDetail
window.actorStudio.detail=()=>({metadata:actors.get('detail')?.detail?.metadata,graph:actors.get('detail')?.detail?.graph?.stats,
  graphError:actors.get('detail')?.detail?.graphError,face:Array.from(currentFace),
  tongue:{...currentTongue},affect:currentAffect?{...currentAffect}:null,bioframe:{...bioframeStats},
  ocular:ocularActorStats(actors.get('detail')?.detail?.ocular),
  eyelids:actors.get('detail')?.detail?.eyelids?.getStats(),
  optics:actors.get('detail')?.detail?.optics?{enabled:actors.get('detail').detail.optics.enabled,eyes:actors.get('detail').detail.optics.eyes.length}:null})
window.actorStudio.sceneStats=()=>{
  const actor=actors.get(active),meshes=[]
  actor?.group.traverse(object=>{
    if(object.isMesh)meshes.push({name:object.name,vertices:object.geometry.attributes.position.count,
      morphs:object.morphTargetInfluences?.length||0,
      finite:Array.from(object.geometry.attributes.position.array).every(Number.isFinite)})
  })
  return {active,meshes,renderer:localRendererName}
}
function formatPs2Telemetry(t){
  if(!t||typeof t!=='object')return ''
  const parts=[]
  if(Number.isFinite(t.fps)&&t.fps>0)parts.push(`${Math.round(t.fps)} fps`)
  if(Number.isFinite(t.rtt_ms)&&t.rtt_ms>=0)parts.push(`RTT ${Math.round(t.rtt_ms)} ms`)
  if(Number.isFinite(t.bitrate_kbps)&&t.bitrate_kbps>=0)parts.push(`${Math.round(t.bitrate_kbps)} kbps`)
  if(Number.isFinite(t.qp)&&t.qp>=0)parts.push(`QP ${Math.round(t.qp)}`)
  return parts.join(' · ')
}
async function switchRenderMode(nextMode,useLocalIfOffline=false){
  const mode=nextMode==='ue5-ps2'?'ue5-ps2':'threejs'
  const token=++ps2Token
  const videoEl=el('ps2-video'),statusEl=el('ps2-status'),teleEl=el('ps2-telemetry')
  if(ps2Client){
    try{ps2Client.disconnect?.();ps2Client.destroy?.()}catch{}
    ps2Client=null
  }
  renderMode=mode
  document.body.dataset.renderer=mode
  el('render-mode').value=mode
  if(mode==='threejs'){
    prepareLocalView()
    if(videoEl){videoEl.hidden=true;videoEl.srcObject=null}
    if(statusEl){statusEl.hidden=true;statusEl.textContent=''}
    if(teleEl){teleEl.hidden=true;teleEl.textContent=''}
    canvas.hidden=false
    if(!actors.has(desired))await actor(desired)
    shapeCamera();dirty=true
    return
  }
  releaseLocalView()
  canvas.hidden=true
  if(videoEl)videoEl.hidden=false
  if(statusEl){statusEl.hidden=false;statusEl.textContent='正在连接 UE5 Pixel Streaming 2 (127.0.0.1:8888)...'}
  if(teleEl){teleEl.hidden=false;teleEl.textContent=''}
  try{
    const psUrl=new URL('./pixel-streaming.js',import.meta.url).href
    const mod=await import(/* @vite-ignore */ psUrl)
    if(token!==ps2Token||renderMode!=='ue5-ps2')return
    if(typeof mod?.mountPixelStreamingViewport!=='function')throw Error('pixel-streaming.js 缺少 mountPixelStreamingViewport')
    const client=mod.mountPixelStreamingViewport({
      container:stage,
      videoEl,
      signallingUrl:'ws://127.0.0.1:8888',
      // The studio's Epic input channel expects a binary message id.
      // Attention already travels over HTTP. Do not send a raw JSON '{' as id 123.
      jsonDataChannel:false,
      onAttentionClick(info){
        if(token!==ps2Token||renderMode!=='ue5-ps2')return
        if(info?.attentionPosted)return
        const u=Number.isFinite(info?.u)?THREE.MathUtils.clamp(info.u,0,1):0.5
        const v=Number.isFinite(info?.v)?THREE.MathUtils.clamp(info.v,0,1):0.5
        const target=Array.isArray(info?.target)&&info.target.length===3&&info.target.every(Number.isFinite)
          ?info.target:[(u-0.5)*0.8,1.55+(0.5-v)*0.5,0.92]
        fetch('/api/attention',{
          method:'POST',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify({target,space:'world',salience:0.85,duration_s:3.0,label:'ps2_click'}),
        }).catch(()=>{})
      },
      onStatus(st){
        if(token!==ps2Token||renderMode!=='ue5-ps2')return
        if(typeof st==='string'){
          if(statusEl&&st.trim())statusEl.textContent=st
        }else if(st&&typeof st==='object'){
          if(st.state==='connected')useLocalIfOffline=false
          if(useLocalIfOffline&&['waiting','offline','error'].includes(st.state)){
            useLocalIfOffline=false
            queueMicrotask(async()=>{
              if(token!==ps2Token)return
              await switchRenderMode('threejs').catch(problem)
              if(renderMode==='threejs'){statusEl.hidden=false;statusEl.textContent='UE5 场景未连接，当前显示 Three.js'}
            })
            return
          }
          const msg=st.message||st.text||st.state||''
          if(statusEl&&typeof msg==='string'&&msg.trim())statusEl.textContent=msg
          const telStr=formatPs2Telemetry(st.telemetry||st)
          if(teleEl&&telStr)teleEl.textContent=telStr
        }
      },
    })
    if(token!==ps2Token||renderMode!=='ue5-ps2'){
      try{client?.disconnect?.();client?.destroy?.()}catch{}
      return
    }
    ps2Client=client
    await client.connect?.()
  }catch(err){
    if(token!==ps2Token||renderMode!=='ue5-ps2')return
    if(statusEl){statusEl.hidden=false;statusEl.textContent='UE5 推流不可用：'+(err?.message||String(err))}
  }
}
el('render-mode').onchange=e=>{
  const mode=e.target.value, url=new URL(location.href)
  url.searchParams.set('render',mode==='ue5-ps2'?'ue5':'threejs')
  history.replaceState(null,'',url)
  switchRenderMode(mode).catch(problem)
}
async function init(){
  meta=await (await fetch('/api/meta')).json()
  el('speech-notice').hidden=!meta.cloud_speech
  el('expression-option').hidden=!meta.continuous_expression
  const options=new URLSearchParams(location.search)
  const dialogueName=options.get('dialogue')??(options.get('conversation')==='1'?'generic':null)
  const dialogue=meta.continuous_expression && meta.response_profiles?.includes(dialogueName)
  const profile=options.get('expression') ?? (dialogue?'coordinated':null)
  el('continuous-expression').checked=Boolean(meta.continuous_expression) && ['continuous','coordinated'].includes(profile)
  el('coordinated-expression').checked=profile==='coordinated'
  const syncOptions=()=>{el('smile-option').hidden=!meta.continuous_expression||!el('continuous-expression').checked}
  el('continuous-expression').onchange=syncOptions
  syncOptions()
  const carry=el('carry-performance')
  if (meta.continuous_expression && dialogueName!=='off') carry.dataset.dialogue=dialogue?dialogueName:'generic'
  carry.checked=options.get('carry')==='1'||(dialogue&&!options.has('carry'))
  el('carry-performance').onchange=resetSession
  for(const [key,choice] of Object.entries(meta.primary_affects??{}))
    el('primary-affects').append(new Option(choice.label,'affect:'+key))
  await initReactions(()=>stop(),{
    prime:prepareOutput,play,
    interrupt:id=>{if(autoReplyId===id)stop('已停下',false,true)}
  }).catch(err=>{el('reaction-status').textContent=err.message})
  const neutralResult=await fetch('/web/neutral.json');if(neutralResult.ok)neutral=await neutralResult.json()
  for(const key of meta.models){
    const label=key==='V10-DualPath-60Hz'?'H-dialogue 身体 + V10 面部 · 60 Hz':'H-dialogue · 分层说话';
    el('model').add(new Option(label,key))
  }
  const params=new URLSearchParams(location.search)
  if(params.get('eyelids')==='original')el('detail-eyelids').checked=false
  const detailAvailable=(await fetch('/assets/detailed-actor.glb',{method:'HEAD'})).ok
  el('detailed').disabled=!detailAvailable
  const requested=params.get('view')
  desired=requested?(['portrait','full','detail'].includes(requested)?requested:'portrait'):
    params.has('export')?'portrait':null
  const diagnostic=params.has('export')
  const rendererParam=params.get('render')
  const useStage=!diagnostic&&(rendererParam==='ue5'||(rendererParam!=='threejs'&&!params.has('view')))
  el('model').value=meta.default
  el('render-mode').disabled=diagnostic
  await switchRenderMode(useStage?'ue5-ps2':'threejs',useStage&&rendererParam!=='ue5')
  el('status').textContent='已就绪'
  el('play').disabled=!meta.models.length
  const updateWarmth=async()=>{
    const response=await fetch('/api/voice')
    if(!response.ok)return
    const voice=await response.json()
    if(!live)el('status').textContent=voice.state==='ready'?'已就绪':voice.state==='error'?'语音加载失败':'语音预热中'
    if(voice.state==='loading')setTimeout(()=>updateWarmth().catch(()=>{}),2200)
  }
  updateWarmth().catch(()=>{})
  if(params.has('export')){
    // Offline review uses the same pose, tissue solver, lighting and renderer as live playback.
    window.actorStudio.renderBioFrame=(frame,dt=1/30)=>{
      if(!isValidBioFrame(frame))throw Error('无效的 BioFrame')
      pose({bioframe:frame,dt})
      renderer.render(scene,camera)
      return canvas.toDataURL('image/jpeg',.93).split(',')[1]
    }
  }else{
    connectBioFrame()
  }
  stats.state='ready';draw()
}
init().catch(problem)
