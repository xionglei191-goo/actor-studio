import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {createEyeRenderer} from './ocular/render-pipeline.js'
import {createPhysiology} from './ocular/physiology.js'
import {attachScanEyelidsV6} from './ocular/scan-eyelids-v6.js'
import {attachScanFaceV6,createScanNormalComposer} from './scan-v6/face-driver.js'
import {attachScanOpticsV6} from './scan-v6/optics.js'
import {createHeadPerformance} from './scan-v6/performance.js'
import {AFFECT_PRESETS} from './v9/affect-muscles-v9.js'
import {bindScanNasalSurface} from './respiratory-surface.js'
import {attachSoftTissueV9} from './v9/soft-tissue-driver-v9.js'

const el=id=>document.getElementById(id),stage=el('stage')
const renderer=new T.WebGLRenderer({canvas:el('canvas'),antialias:true,powerPreference:'high-performance',preserveDrawingBuffer:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.toneMapping=T.ACESFilmicToneMapping
renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap
const scene=new T.Scene();scene.background=new T.Color('#30383b')
const poseRoot=new T.Group(),contentRoot=new T.Group(),neckPivot=new T.Vector3(0,-95,-38)
poseRoot.position.copy(neckPivot);contentRoot.position.copy(neckPivot).negate();poseRoot.add(contentRoot);scene.add(poseRoot)
const camera=new T.PerspectiveCamera(28,1,2,1800),orbit=new OrbitControls(camera,renderer.domElement)
orbit.enableDamping=true;orbit.target.set(0,-35,0);orbit.minDistance=90;orbit.maxDistance=1100
const room=new RoomEnvironment(),pmrem=new T.PMREMGenerator(renderer),environment=pmrem.fromScene(room,.03)
scene.environment=environment.texture;scene.environmentIntensity=.32;room.dispose();pmrem.dispose()
const key=new T.DirectionalLight('#fff1e4',2.2),fill=new T.DirectionalLight('#dce8ff',.65),hemi=new T.HemisphereLight('#d5dfdd','#44362c',.35)
key.castShadow=true;key.shadow.mapSize.set(4096,4096);Object.assign(key.shadow.camera,{left:-180,right:180,top:170,bottom:-200,near:1,far:1000});key.shadow.bias=-.00002;key.shadow.normalBias=.08
fill.position.set(200,80,260);scene.add(key,key.target,fill,hemi)
fill.castShadow=true;fill.shadow.mapSize.set(2048,2048)
Object.assign(fill.shadow.camera,{left:-100,right:100,top:100,bottom:-150,near:1,far:800});fill.shadow.bias=-.000015;fill.shadow.normalBias=.04
const pipeline=createEyeRenderer(renderer,scene,camera),settings={view:'face',identity:'source',angle:-38,exposure:1,diffusion:true,normal:true,identityColor:true,hair:true,foveated:true,multiRate:true,manual:false,blink:0,jaw:0,gazeYaw:0,gazePitch:0,pupil:null,paused:false,v9Preset:'live',v9StrainViz:false,v9TmjDeg:0,v9Smile:0,v9Pucker:0,v9Frown:0,v9Brow:0}
let model=null,hairModel=null,eyeWetMaterial=null,dirty=true,forceFull=true,pendingScissor=null,ready=false,skinMaterial=null,identityFit=null
let rig=null,meta=null,performanceTrack=null,neutral={},clock=0,totalTime=0,automation=false
let bioSocket=null,bioReconnectTimer=null,bioReconnectMs=250,latestBioFrame=null
const bioframeStats={connected:false,frames:0,seq:-1,stage:'listening',reconnects:0,lastTimestampMs:null}
const face=new Float32Array(51),heldL2=new Float32Array(51),tongue4=new Float32Array(4),lastSpokenFace=new Float32Array(51)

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
 ws.onopen=()=>{if(bioSocket!==ws)return;bioframeStats.connected=true;bioReconnectMs=250}
 ws.onmessage=ev=>{
  if(bioSocket!==ws||typeof ev.data!=='string')return
  let parsed
  try{parsed=JSON.parse(ev.data)}catch{return}
  if(!isValidBioFrame(parsed))return
  latestBioFrame=parsed
  bioframeStats.frames++;bioframeStats.seq=parsed.seq;bioframeStats.stage=parsed.clock.stage;bioframeStats.lastTimestampMs=parsed.timestamp_ms
 }
 ws.onerror=()=>{}
 ws.onclose=()=>{
  if(bioSocket===ws)bioSocket=null
  bioframeStats.connected=false
  scheduleBioReconnect()
 }
}
function scheduleBioReconnect(){
 if(bioReconnectTimer!==null)return
 const delay=bioReconnectMs
 bioReconnectMs=Math.min(4000,bioReconnectMs*2)
 bioReconnectTimer=setTimeout(()=>{bioReconnectTimer=null;bioframeStats.reconnects++;connectBioFrame()},delay)
}
const headQuaternion=new T.Quaternion(),headB=new T.Quaternion(),restHead=new T.Quaternion(),lastSpokenHead=new T.Quaternion(),lastFullHead=new T.Quaternion(),lastFullCam=new T.Matrix4(),targetInHead=new T.Vector3(),projTmp=new T.Vector3(),drawSize=new T.Vector2()
let lastL2Bucket=-1,lastL1Bucket=-1,l1KnotA=new T.Quaternion(),l1KnotB=new T.Quaternion(),postSpeechHold=0,preSpeechTime=0,prevPerfState='idle'
const multiRateStats={l0Hz:1,l1Hz:15,l2Hz:30,l3Hz:60,l2Updates:0,l3Updates:0,partialScissorFrames:0,fullFrames:0}
const oralAperture={value:new T.Vector2(24,.25)}
let identityRequest=0,identityLoading=false,viewRequest=0,variantsRequest,available,cameraRequest,appearanceRequest,hairRequest,materialsRequest,loadedVariantPrefix=null
const loader=new T.TextureLoader(),maps=new Map()
async function json(url){
 const response=await fetch(url)
 if(!response.ok)throw Error(`载入 ${url} 失败（${response.status}）`)
 return response.json()
}
function isFittedIdentity(which=settings.identity){return which==='v9'||which==='fitted'||which==='fitted-v6'}
function runtimePrefix(which=settings.identity){
 if((which==='v9'||which==='fitted')&&available?.fittedV8)return '/assets/runtime/v8/'
 return '/assets/runtime/'
}
function variants(){
 return variantsRequest??=json('/variants').then(info=>{
  available=info
  const optV9=el('identity').querySelector('option[value="v9"]')
  const optV8=el('identity').querySelector('option[value="fitted"]')
  const optV6=el('identity').querySelector('option[value="fitted-v6"]')
  if(optV9)optV9.disabled=!info.v9SoftTissue
  if(optV8)optV8.disabled=!(info.fitted||info.fittedV8)
  if(optV6)optV6.disabled=!info.fitted
  document.querySelector('[data-view="reference"]').disabled=!info.referenceCamera
  return info
 }).catch(error=>{variantsRequest=null;throw error})
}
function calibration(prefix=runtimePrefix()){
 if(loadedVariantPrefix!==prefix){cameraRequest=null;appearanceRequest=null;if(hairModel){hairModel.removeFromParent();disposeHead(hairModel);hairModel=null}hairRequest=null;loadedVariantPrefix=prefix}
 return cameraRequest??=json(prefix+'identity-fit.json').then(info=>identityFit=info)
  .catch(error=>{cameraRequest=null;throw error})
}
async function texture(path,color=false){
 if(maps.has(path))return maps.get(path)
 const map=await loader.loadAsync('/assets/Textures/JPG/'+path)
 map.userData.sourceSize=[map.image.width,map.image.height]
 // The oral cavity occupies a small screen area even in the eye/face close-up.
 // Keep source files intact while avoiding four 8K oral textures in GPU memory.
 if(path.startsWith('Mouth/')&&Math.max(map.image.width,map.image.height)>2048&&new URLSearchParams(location.search).get('mouthTextures')!=='source'){
  const scale=2048/Math.max(map.image.width,map.image.height)
  map.image=await createImageBitmap(map.image,{resizeWidth:Math.round(map.image.width*scale),resizeHeight:Math.round(map.image.height*scale),resizeQuality:'high',colorSpaceConversion:'none',premultiplyAlpha:'none'})
 }
 map.userData.residentSize=[map.image.width,map.image.height]
 map.flipY=false;map.colorSpace=color?T.SRGBColorSpace:T.NoColorSpace;map.anisotropy=8;maps.set(path,map);return map
}
function skinShader(material){
 const capture={value:0};material.userData.diffusionCapture=capture
 material.userData.identityStrength={value:0}
 material.userData.portraitColor={value:material.map}
 material.userData.portraitGlobalTint={value:new T.Vector3(1,1,1)}
 material.userData.portraitRefChroma={value:new T.Vector3(1.414,.904,.737)}
 material.userData.v9Active={value:0}
 material.userData.v9Vasodilation={value:0}
 material.userData.v9StrainViz={value:0}
 material.customProgramCacheKey=()=>'scan-head-diffuse-chroma-oral-v9-biophysics'
 material.onBeforeCompile=shader=>{
  shader.uniforms.skinCapture=capture;shader.uniforms.portraitColor=material.userData.portraitColor;shader.uniforms.portraitStrength=material.userData.identityStrength
  shader.uniforms.portraitGlobalTint=material.userData.portraitGlobalTint;shader.uniforms.portraitRefChroma=material.userData.portraitRefChroma
  shader.uniforms.v9Active=material.userData.v9Active;shader.uniforms.v9Vasodilation=material.userData.v9Vasodilation;shader.uniforms.v9StrainViz=material.userData.v9StrainViz
  shader.vertexShader='attribute vec2 portraitUv; attribute float portraitWeight; attribute float scanOralOcclusion; attribute vec3 v9Strain; attribute float v9Vascular; attribute vec3 v9LangerDir; varying vec2 vPortraitUV; varying float vPortraitWeight; varying float vScanOral; varying vec3 vV9Strain; varying float vV9Vasc; varying vec3 vV9LangerView; varying float vV9WrinkleCoord;\n'+shader.vertexShader
  shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',`#include <begin_vertex>
   vPortraitUV=portraitUv;vPortraitWeight=portraitWeight;vScanOral=scanOralOcclusion;
   vV9Strain=v9Strain;vV9Vasc=v9Vascular;
   vV9LangerView=normalize((modelViewMatrix*vec4(v9LangerDir,0.)).xyz+vec3(1e-5));
   vec3 v9PosMm=(modelMatrix*vec4(position,1.)).xyz;
   vec3 v9PerpMm=normalize(cross(vec3(0.,0.,1.),v9LangerDir)+vec3(1e-4));
   vV9WrinkleCoord=dot(v9PosMm,v9PerpMm);`)
  shader.fragmentShader='uniform float skinCapture; uniform sampler2D portraitColor; uniform float portraitStrength; uniform vec3 portraitGlobalTint; uniform vec3 portraitRefChroma; uniform float v9Active; uniform float v9Vasodilation; uniform float v9StrainViz; varying vec2 vPortraitUV; varying float vPortraitWeight; varying float vScanOral; varying vec3 vV9Strain; varying float vV9Vasc; varying vec3 vV9LangerView; varying float vV9WrinkleCoord;\n'+shader.fragmentShader
  shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
   vec3 targetSample=textureLod(portraitColor,clamp(vPortraitUV,0.,1.),2.5).rgb;
   float targetY=max(.015,dot(targetSample,vec3(.2126,.7152,.0722)));
   vec3 globalTint=mix(vec3(1.),portraitGlobalTint,portraitStrength);
   diffuseColor.rgb*=globalTint;
   vec3 donorBroad=max(vec3(.01),textureLod(map,vMapUv,6.).rgb*globalTint);
   float donorY=max(.01,dot(donorBroad,vec3(.2126,.7152,.0722)));
   float nonOral=1.-smoothstep(.01,.18,vScanOral);
   // Harmonize portrait-occluded skin (eyelids, crease, ears, neck) to the calibrated
   // East Asian reference chroma and micro-contrast so pw=0 eyelids match pw=1 orbital skin seamlessly.
   vec3 donorChroma=donorBroad/donorY;
   float isLipUv=(1.-smoothstep(.08,.14,abs(vMapUv.x-.5)))*smoothstep(.47,.52,vMapUv.y)*(1.-smoothstep(.63,.68,vMapUv.y));
   float skinHarmonize=portraitStrength*nonOral*(1.-.72*isLipUv);
   vec3 balancedDonorChroma=mix(donorChroma,portraitRefChroma,.78*skinHarmonize);
   vec3 rawRatio=clamp(diffuseColor.rgb/donorBroad,vec3(.48),vec3(1.8));
   float ratioLuma=max(.05,dot(rawRatio,vec3(.2126,.7152,.0722)));
   vec3 temperedRatio=mix(rawRatio,mix(vec3(ratioLuma),rawRatio,.42),skinHarmonize);
   vec3 donorDetail=pow(temperedRatio,vec3(mix(1.,.46,skinHarmonize)));
   vec3 harmonizedDonor=balancedDonorChroma*donorY*donorDetail;
   // Guard portrait chroma against cool studio bokeh or dark hair wisps near brow/temple edges.
   vec3 rawTargetChroma=targetSample/targetY;
   float warmValid=smoothstep(.98,1.14,rawTargetChroma.r/max(.01,rawTargetChroma.g))
    *(1.-smoothstep(.90,1.03,rawTargetChroma.b/max(.01,rawTargetChroma.g)))
    *smoothstep(.03,.085,targetY);
   vec3 safeTargetChroma=mix(portraitRefChroma,clamp(rawTargetChroma,vec3(.88,.62,.42),vec3(2.25,1.12,1.0)),warmValid);
   vec3 pigmentDetail=pow(temperedRatio,vec3(.36));
   vec3 targetAlbedo=safeTargetChroma*donorY*pigmentDetail;
   float effWeight=clamp(vPortraitWeight*portraitStrength,0.,1.)*mix(.2,1.,warmValid);
   diffuseColor.rgb=mix(harmonizedDonor,targetAlbedo,effWeight);
   // Phase 4 Micro-Element Skin Biophysics: Beer-Lambert hemoglobin perfusion + organic crease micro-AO
   if(v9Active>.5){
    float v9Comp=smoothstep(.028,.22,-vV9Strain.y)*nonOral;
    float v9Stretch=clamp(vV9Strain.x+vV9Strain.y,0.,.75)*nonOral;
    float deltaHb=vV9Vasc*(v9Vasodilation*.48-v9Stretch*.14+v9Comp*.09);
    vec3 hbTrans=exp(-deltaHb*vec3(.10,.58,.68));
    diffuseColor.rgb*=clamp(hbTrans,vec3(.74),vec3(1.18));
    diffuseColor.rgb*=1.-v9Comp*.085;
    if(v9StrainViz>.5){
     float cHeat=clamp(-vV9Strain.y/.15,0.,1.)*nonOral;
     float sHeat=clamp((vV9Strain.x+vV9Strain.y)/.28,0.,1.)*nonOral;
     diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.95,.18,.10),cHeat*.78);
     diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.14,.52,.96),sHeat*.65);
    }
   }
  `)
  shader.fragmentShader=shader.fragmentShader.replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
   if(v9Active>.5){
    float v9CompR=clamp(-vV9Strain.y,0.,.40);
    float v9StretchR=clamp(vV9Strain.x+vV9Strain.y,0.,.70);
    roughnessFactor=clamp(roughnessFactor*(1.-.16*v9StretchR+.14*v9CompR),.18,.98);
   }`)
  shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_maps>',`vec3 v9GeoNormal=normal;
   #include <normal_fragment_maps>
   if(v9Active>.5){
    float v9CompN=smoothstep(.025,.20,-vV9Strain.y)*(1.-smoothstep(.01,.18,vScanOral));
    if(v9CompN>.002){
     // Amplify authentic scanned 8K skin micro-folds & pores in compressed regions (zero synthetic stripes!)
     normal=normalize(mix(v9GeoNormal,normal,1.+1.15*v9CompN));
    }
   }`)
  shader.fragmentShader=shader.fragmentShader.replace('#include <aomap_fragment>',`#include <aomap_fragment>
   float oralVisibility=mix(1.,.12,clamp(vScanOral,0.,1.));
   reflectedLight.indirectDiffuse*=oralVisibility;
   reflectedLight.indirectSpecular*=oralVisibility;`)
  shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`if(skinCapture>.5){outgoingLight=reflectedLight.directDiffuse+reflectedLight.indirectDiffuse;diffuseColor.a=1.;}\n#include <opaque_fragment>`)
 }
 return material
}
function oralShader(material){
 material.customProgramCacheKey=()=> 'scan-oral-solid-angle-v6'
 material.onBeforeCompile=shader=>{
  shader.uniforms.scanOralAperture=oralAperture
  shader.vertexShader='attribute float scanOralDepth;varying float vScanOralDepth;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvScanOralDepth=scanOralDepth;')
  shader.fragmentShader='uniform vec2 scanOralAperture;varying float vScanOralDepth;\n'+shader.fragmentShader
  shader.fragmentShader=shader.fragmentShader.replace('#include <aomap_fragment>',`#include <aomap_fragment>
   // Approximate the fraction of ambient light entering through the lip opening.
   // Actual direct-light occlusion remains in the two geometric shadow maps.
   float apertureArea=scanOralAperture.x*scanOralAperture.y;
   float depth=max(0.,vScanOralDepth);
   float oralAmbient=clamp(apertureArea/(apertureArea+.52*depth*depth),.085,1.);
   reflectedLight.indirectDiffuse*=oralAmbient;
   reflectedLight.indirectSpecular*=mix(.35,1.,oralAmbient);`)
 }
 return material
}
async function materials(){
 const [color,normal,rough,spec,eyeColor,eyeNormal,eyeRough,toothColor,toothNormal,toothRough,toothOcclusion,tongueColor,tongueNormal,tongueRough]=await Promise.all([
  texture('Face/Face_Albedo.jpg',true),texture('Face/Face_Normal.jpg'),texture('Face/Face_Roughness.jpg'),texture('Face/Face_Specular.jpg'),
  texture('Eyes/Eyes_Balls_Diffuse.jpg',true),texture('Eyes/Eyes_Balls_Normals.jpg'),texture('Eyes/Eyes_Balls_Roughness.jpg'),
  texture('Mouth/Teeth_diffuse.jpg',true),texture('Mouth/Teeth_Normal.jpg'),texture('Mouth/Teeth_Roughness.jpg'),texture('Mouth/Teeth_occlusion.jpg'),
  texture('Mouth/Tongue_Diffuse.jpg',true),texture('Mouth/Tongue_Normal.jpg'),texture('Mouth/Tongue_Roughness.jpg')])
 skinMaterial=skinShader(new T.MeshPhysicalMaterial({map:color,normalMap:normal,normalScale:new T.Vector2(1,1),roughnessMap:rough,roughness:.86,
  specularColorMap:spec,specularIntensity:.78,ior:1.44,clearcoat:.018,clearcoatRoughness:.52}))
 skinMaterial.name='Scan skin, separate albedo normal roughness specular';skinMaterial.userData.sourceNormal=normal
 return {skin:skinMaterial,eye:new T.MeshPhysicalMaterial({map:eyeColor,normalMap:eyeNormal,normalScale:new T.Vector2(.6,.6),roughnessMap:eyeRough,roughness:.8,ior:1.38,specularIntensity:.7}),
  hair:new T.MeshPhysicalMaterial({color:'#382b23',roughness:.51,ior:1.55,specularIntensity:.35}),
  // The supplied lens is an artist-built surface, not our calibrated optical
  // shell. Preserve its thin reflective layer without screen-space refraction.
  lens:new T.MeshPhysicalMaterial({color:0x000000,roughness:.064,transparent:true,blending:T.AdditiveBlending,ior:1.376,specularIntensity:1,depthWrite:false}),
  water:(eyeWetMaterial=new T.MeshPhysicalMaterial({color:0x000000,roughness:.12,transparent:true,blending:T.AdditiveBlending,depthWrite:false,ior:1.336})),
  teeth:oralShader(new T.MeshPhysicalMaterial({map:toothColor,normalMap:toothNormal,normalScale:new T.Vector2(.5,.5),roughnessMap:toothRough,roughness:.52,aoMap:toothOcclusion,aoMapIntensity:.80,ior:1.52,clearcoat:.18,clearcoatRoughness:.14})),
  mouth:oralShader(new T.MeshPhysicalMaterial({map:tongueColor,normalMap:tongueNormal,normalScale:new T.Vector2(.52,.52),roughnessMap:tongueRough,roughness:.46,ior:1.38,clearcoat:.28,clearcoatRoughness:.16}))}
}
function fittedAppearance(prefix=runtimePrefix()){
 return appearanceRequest??=Promise.all([loader.loadAsync('/assets/runtime/identity-reference.png'),
  json(prefix+'identity-color.json'),calibration(prefix)]).then(([portrait,colorFit])=>{
   portrait.flipY=false;portrait.colorSpace=T.SRGBColorSpace;portrait.anisotropy=8
   skinMaterial.userData.portraitColor.value=portrait
   skinMaterial.userData.portraitGlobalTint.value.fromArray(colorFit.globalChromaRatio)
   if(colorFit.referenceChroma)skinMaterial.userData.portraitRefChroma.value.fromArray(colorFit.referenceChroma)
  }).catch(error=>{appearanceRequest=null;throw error})
}
async function showHair(){
 if(!isFittedIdentity()||!settings.hair||!(available?.hair||available?.fittedV8))return
 try{
  const prefix=runtimePrefix(settings.identity)
  const hairUrl=prefix==='/assets/runtime/v8/'?'/assets/runtime/v8/identity-hair.glb':available.hairV6?'/assets/runtime/v6/identity-hair.glb':'/assets/runtime/identity-hair.glb'
  hairRequest??=new GLTFLoader().loadAsync(hairUrl).then(gltf=>{
   hairModel=gltf.scene;hairModel.visible=false
   hairModel.traverse(o=>{if(o.isMesh){o.castShadow=o.material.userData.castShadow!==false;o.receiveShadow=true}})
   contentRoot.add(hairModel)
  }).catch(error=>{hairRequest=null;throw error})
  await hairRequest;applyMaterialSettings();dirty=true;forceFull=true
 }catch(error){if(isFittedIdentity()&&settings.hair)el('status').textContent='发型暂时无法载入 · '+error.message}
}
function disposeHead(object){object?.traverse(o=>o.geometry?.dispose())}
async function loadIdentity(which){
 if(!['source','v9','fitted','fitted-v6'].includes(which))throw Error('无此人物形状：'+which)
 const request=++identityRequest
 identityLoading=true
 try{
 if(model&&settings.identity===which){
  el('identity').value=which;el('status').textContent='可旋转 · 本地实时'
  await showHair();return request===identityRequest
 }
 el('status').textContent='正在载入人物形状'
 const mats=await (materialsRequest??=materials().catch(error=>{materialsRequest=null;throw error}))
 if(request!==identityRequest)return false
 const info=await variants()
 if(request!==identityRequest)return false
 const fitted=isFittedIdentity(which)
 const prefix=runtimePrefix(which)
 if(fitted){
  if(which==='v9'&&!info.v9SoftTissue)throw Error('v9 神经软组织场尚未就绪')
  if(which==='fitted'&&!(info.fitted||info.fittedV8))throw Error('参考人物拟合资源尚未就绪')
  if(which==='fitted-v6'&&!info.fitted)throw Error('v6 拟合资源尚未就绪')
  await fittedAppearance(prefix)
  if(request!==identityRequest)return false
 }
 const file=fitted?(prefix+'identity-fitted-head.glb'):'/assets/runtime/source-head.glb'
 const gltf=await new GLTFLoader().loadAsync(file)
 if(request!==identityRequest){disposeHead(gltf.scene);return false}
 const next=gltf.scene
 next.traverse(o=>{
  if(!o.isMesh)return
  const name=o.name.replaceAll('_',' ')
  if(name==='Head'){
   const geometry=o.geometry,count=geometry.attributes.position.count
   geometry.setAttribute('portraitUv',geometry.getAttribute('uv1')??new T.Float32BufferAttribute(new Float32Array(count*2),2))
   geometry.setAttribute('portraitWeight',geometry.getAttribute('_portrait_weight')??new T.Float32BufferAttribute(new Float32Array(count),1))
   geometry.setAttribute('scanOralOcclusion',new T.Float32BufferAttribute(new Float32Array(count),1))
   geometry.setAttribute('v9Strain',new T.Float32BufferAttribute(new Float32Array(count*3),3))
   geometry.setAttribute('v9Vascular',new T.Float32BufferAttribute(new Float32Array(count).fill(.14),1))
   const lArr=new Float32Array(count*3);for(let i=0;i<count;i++)lArr[3*i]=1
   geometry.setAttribute('v9LangerDir',new T.Float32BufferAttribute(lArr,3))
  }
  if(name==='Teeth'||name==='Tongue')o.geometry.setAttribute('scanOralDepth',new T.Float32BufferAttribute(new Float32Array(o.geometry.attributes.position.count),1))
  o.material=name==='Head'?mats.skin:name.startsWith('Realtime')?mats.eye:name.startsWith('Lens')?mats.lens:name==='Eye Wet'?mats.water:
   name==='Brows'||name==='Lashes'?mats.hair:name==='Teeth'?mats.teeth:mats.mouth
  o.castShadow=!name.startsWith('Lens')&&name!=='Eye Wet';o.receiveShadow=true
 })
 rig?.undoLidMaterial();rig?.eyes.dispose();rig?.optics.dispose();rig=null
 if(model){model.removeFromParent();disposeHead(model)}
 model=next;contentRoot.add(model)
 if(fitted)await attachRig(prefix,which==='v9')
 settings.identity=which;el('identity').value=which;applyMaterialSettings();el('identity-color').disabled=!fitted
 el('model-note').textContent=which==='v9'
  ?`v9 第一性原理物理连续介质 (${info.v9Resolution||'local_12k'} · ${info.v9Tets||14532}四面体) · 43肌+双相TMJ · 兰格氏动态微皱纹与血红蛋白灌注。`
  :which==='fitted'&&info.fittedV8?'东亚三维骨相校准 (v8) · 四自由度守恒舌体 · 瞳孔唤醒与异频局部重绘。':fitted?'平面扫描拟合 (v6 对照) · 连续眼睑与口颌驱动。':'原始扫描基准，仅用于静态对照。'
 ready=true;el('status').textContent='可旋转 · 本地实时';dirty=true;forceFull=true;pipeline.reset()
 await showHair();return request===identityRequest
 }catch(error){
  if(request!==identityRequest)return false
  el('identity').value=settings.identity;el('status').textContent='载入失败 · '+error.message
  throw error
 }finally{if(request===identityRequest)identityLoading=false}
}
function illuminate(){const a=settings.angle*Math.PI/180;key.position.set(350*Math.sin(a),190,350*Math.cos(a));key.target.position.set(0,-20,0);rig?.optics.setLighting({keyPosition:key.position.toArray(),keyTarget:key.target.position.toArray(),fillPosition:fill.position.toArray(),keyIntensity:key.intensity,fillIntensity:fill.intensity});dirty=true}
function referenceCamera(){
 if(!identityFit)return
 const c=identityFit.camera,r=c.rotationCanonicalToCameraCV,t=c.translationCameraCV_mm
 // CV looks along +Z with Y down. Three.js looks along -Z with Y up.
 const worldToCamera=new T.Matrix4().set(r[0][0],r[0][1],r[0][2],t[0],-r[1][0],-r[1][1],-r[1][2],-t[1],-r[2][0],-r[2][1],-r[2][2],-t[2],0,0,0,1)
 worldToCamera.invert().decompose(camera.position,camera.quaternion,camera.scale)
 camera.fov=T.MathUtils.radToDeg(2*Math.atan(1024/(2*c.focalPxAssumed)))
 const cropHeight=800,cropWidth=cropHeight*stage.clientWidth/stage.clientHeight
 camera.setViewOffset(1536,1024,768-cropWidth/2,360-cropHeight/2,cropWidth,cropHeight)
 const forward=new T.Vector3(0,0,-1).applyQuaternion(camera.quaternion),headCenter=new T.Vector3(0,-35,0)
 orbit.target.copy(camera.position).addScaledVector(forward,headCenter.sub(camera.position).dot(forward))
 camera.updateMatrixWorld();camera.updateProjectionMatrix();dirty=true
}
async function view(which){
 const request=++viewRequest
 if(which==='reference'&&!identityFit){
  try{
   if(!(await variants()).referenceCamera)throw Error('当前缺少拟合相机数据')
   await calibration()
  }catch(error){if(request===viewRequest)el('status').textContent=error.message;return false}
  if(request!==viewRequest)return false
 }
 orbit.enableDamping=false;orbit.update()
 settings.view=which;camera.clearViewOffset();camera.fov=28;camera.aspect=stage.clientWidth/stage.clientHeight
 orbit.enabled=which!=='reference'
 document.querySelector('.caption').textContent=which==='reference'?'照片机位对齐 · 切换整脸后可旋转':'拖动转动视角 · 滚轮缩放'
 if(which==='reference'){referenceCamera();return}
 const configs={face:[[0,5,635],[0,-35,0]],eyes:[[0,0,205],[0,0,8]],side:[[245,10,510],[0,-25,0]]};const [p,t]=configs[which]
 camera.position.fromArray(p);orbit.target.fromArray(t);orbit.update();orbit.enableDamping=true;camera.updateProjectionMatrix();camera.updateMatrixWorld();dirty=true
}
function resize(){renderer.setSize(stage.clientWidth,stage.clientHeight,false);camera.aspect=stage.clientWidth/stage.clientHeight;if(settings.view==='reference')referenceCamera();else camera.updateProjectionMatrix();dirty=true;forceFull=true}
function applyMaterialSettings(){
 if(!skinMaterial)return
 const fitted=isFittedIdentity()
 skinMaterial.userData.identityStrength.value=fitted&&settings.identityColor?1:0
 skinMaterial.userData.v9Active.value=settings.identity==='v9'?1:0
 skinMaterial.userData.v9StrainViz.value=settings.v9StrainViz?1:0
 const normal=settings.normal?skinMaterial.userData.sourceNormal:null
 if(skinMaterial.normalMap!==normal){skinMaterial.normalMap=normal;skinMaterial.needsUpdate=true}
 if(hairModel)hairModel.visible=fitted&&settings.hair
 const hasHair=!!(available?.hair||available?.fittedV8)
 el('hair').disabled=!fitted||!hasHair
 el('hair').checked=settings.hair&&(!fitted||hasHair)
 const v9Lab=el('v9-lab');if(v9Lab)v9Lab.style.display=settings.identity==='v9'?'block':'none'
 forceFull=true
}
function projectOrganScissor(includeEyes,includeMouth){
 if(!model||(!includeEyes&&!includeMouth))return null
 renderer.getDrawingBufferSize(drawSize)
 const w=drawSize.x,h=drawSize.y
 if(w<8||h<8)return null
 model.updateMatrixWorld(true);camera.updateMatrixWorld()
 let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity,valid=0
 const addBox=(x0,x1,y0,y1,z0,z1)=>{
  for(const x of [x0,x1])for(const y of [y0,y1])for(const z of [z0,z1]){
   projTmp.set(x,y,z).applyMatrix4(model.matrixWorld).project(camera)
   if(!Number.isFinite(projTmp.x)||!Number.isFinite(projTmp.y)||projTmp.z<-1||projTmp.z>1)continue
   const px=(projTmp.x*.5+.5)*w,py=(projTmp.y*.5+.5)*h
   minX=Math.min(minX,px);maxX=Math.max(maxX,px);minY=Math.min(minY,py);maxY=Math.max(maxY,py);valid++
  }
 }
 if(includeEyes)addBox(-52,52,-14,19,-8,26)
 if(includeMouth)addBox(-34,34,-86,-34,-12,34)
 if(valid<4)return null
 const pad=10,x=Math.max(0,Math.floor(minX-pad)),y=Math.max(0,Math.floor(minY-pad))
 const right=Math.min(w,Math.ceil(maxX+pad)),top=Math.min(h,Math.ceil(maxY+pad))
 return right>x&&top>y?{x,y,width:right-x,height:top-y}:null
}
function render(){
 if(!ready)return
 renderer.toneMappingExposure=settings.exposure
 camera.updateMatrixWorld()
 let camMoved=false
 for(let i=0;i<16;i++)if(Math.abs(camera.matrixWorld.elements[i]-lastFullCam.elements[i])>1e-5){camMoved=true;break}
 const headMoved=1-Math.abs(poseRoot.quaternion.dot(lastFullHead))>2e-7
 const useScissor=(!forceFull&&!camMoved&&!headMoved&&!automation&&settings.foveated&&pendingScissor)?pendingScissor:null
 if(useScissor){
  renderer.shadowMap.autoUpdate=false
  renderer.shadowMap.needsUpdate=false
 }else{
  renderer.shadowMap.autoUpdate=true
  renderer.shadowMap.needsUpdate=true
 }
 pipeline.render({skinDiffusion:settings.diffusion,scissor:useScissor})
 if(!useScissor){
  lastFullCam.copy(camera.matrixWorld);lastFullHead.copy(poseRoot.quaternion)
  forceFull=false;multiRateStats.fullFrames++
 }else multiRateStats.partialScissorFrames++
 pendingScissor=null;dirty=false
}
orbit.addEventListener('change',()=>{dirty=true;forceFull=true});new ResizeObserver(resize).observe(stage)
for(const button of document.querySelectorAll('[data-view]'))button.onclick=()=>{forceFull=true;view(button.dataset.view)}
el('angle').oninput=e=>{settings.angle=+e.target.value;forceFull=true;illuminate()};el('exposure').oninput=e=>{settings.exposure=+e.target.value;dirty=true;forceFull=true}
el('diffusion').onchange=e=>{settings.diffusion=e.target.checked;dirty=true;forceFull=true}
el('normal').onchange=e=>{settings.normal=e.target.checked;applyMaterialSettings();dirty=true;forceFull=true}
el('identity-color').onchange=e=>{settings.identityColor=e.target.checked;applyMaterialSettings();dirty=true;forceFull=true}
el('hair').onchange=e=>{settings.hair=e.target.checked;applyMaterialSettings();dirty=true;forceFull=true;void showHair()}
if(el('foveated'))el('foveated').onchange=e=>{settings.foveated=e.target.checked;dirty=true;forceFull=true}
el('identity').onchange=e=>{void loadIdentity(e.target.value).catch(()=>{})}
async function attachRig(prefix=runtimePrefix(),useV9=false){
 if(!meta){meta=await json('/api/meta');neutral=await json('/web/neutral.json');performanceTrack=createHeadPerformance(meta,{onState:performanceState});connectBioFrame()}
 const isV8=prefix==='/assets/runtime/v8/'
 const lidUrl=isV8?'/assets/runtime/v8/scan-eyelids-v6.json':'/assets/runtime/scan-eyelids-v6.json'
 const faceBase=isV8?'/assets/runtime/v8/face/':'/assets/runtime/v6/face/'
 const auditUrl=isV8?'/assets/runtime/v8/eye-audit.json':'/assets/runtime/v6/eye-audit.json'
 const eyes=await attachScanEyelidsV6(T,model,{metadataUrl:lidUrl,rotateEyes:false,deferNormals:true,restUnfold:isV8?.36:0})
 const undoLidMaterial=eyes.lidNormals.chain(skinMaterial)
 const expressions=await attachScanFaceV6(T,model,{baseURL:faceBase,channelNames:meta.face})
 const v9=useV9?await attachSoftTissueV9(T,model,{baseURL:'/v9-assets/'}):null
 const normalSets=v9?[v9.headIndices,eyes.headIndices]:[expressions.headIndices,eyes.headIndices]
 const normals=createScanNormalComposer(model.getObjectByName('Head'),normalSets,{restUnfold:isV8?.36:0})
 const audit=await json(auditUrl),optics=attachScanOpticsV6(T,model,audit)
 const physiology=['Left','Right'].map(side=>createPhysiology({seed:9454,eyeCenter:audit[side]['Realtime Eyeball '+side].aabbCenter}))
 lastL2Bucket=-1;lastL1Bucket=-1;heldL2.fill(0);lastSpokenFace.fill(0);lastSpokenHead.identity()
 const driveNasal=isV8?bindScanNasalSurface(model.getObjectByName('Head'),expressions.headMatrix):null
 rig={driveNasal,eyes,expressions,v9,normals,optics,physiology,undoLidMaterial};restHead.fromArray(neutral.Head??[0,0,0,1]).invert()
}
function performanceState(state){
 if(state.state==='starting'){settings.manual=false;preSpeechTime=0;postSpeechHold=0}
 if(state.state==='done'&&prevPerfState==='playing')postSpeechHold=.65
 prevPerfState=state.state
 const p=state.plan,tag=p?.objective?` · 目标：${p.objective}`:''
 el('performance-status').textContent=state.state==='starting'?('正在准备声音'+tag):state.state==='playing'?('正在表演'+tag):state.state==='error'?state.error:state.state==='done'?`已播放 ${state.seconds.toFixed(2)} 秒${tag}`:'可播放样片或输入台词'
 const playing=['starting','playing'].includes(state.state);el('speak').disabled=playing;el('stop').disabled=!playing
}
function channel(name){return face[meta.face.indexOf(name)]??0}
function animatePose(frame,dt){
 if(!rig)return
 totalTime+=dt
 face.fill(0);tongue4.fill(0)
 const bf=(!settings.manual&&!automation&&frame?.bioframe&&isValidBioFrame(frame.bioframe))?frame.bioframe:null
 const hasSpeech=!!frame?.a
 const plan=frame?.plan??performanceTrack?.getPlan()??null
 const arousal=bf?.l0_affect?.arousal??(plan?plan.arousal:.28),valence=bf?.l0_affect?.valence??(plan?plan.valence:.15),restraint=bf?.l0_affect?.restraint??(plan?plan.restraint:.15)
 let cognitiveState='listening',l2Updated=true
 if(hasSpeech){
  postSpeechHold=0
  const faceA=frame.faceA??frame.a,faceB=frame.faceB??frame.b,faceT=frame.faceA?frame.faceT:frame.t
  const useMultiRate=settings.multiRate&&!automation&&frame.seconds!==undefined
  const l2Bucket=useMultiRate?Math.floor(frame.seconds*30):-1
  if(!useMultiRate||l2Bucket!==lastL2Bucket){
   for(let i=0;i<51;i++){
    const cname=meta.face[i]
    if(!cname.startsWith('mouth')&&!cname.startsWith('jaw'))heldL2[i]=T.MathUtils.clamp(T.MathUtils.lerp(faceA[i],faceB[i],faceT),0,1)
   }
   lastL2Bucket=l2Bucket;multiRateStats.l2Updates++
  }else l2Updated=false
  for(let i=0;i<51;i++){
   const cname=meta.face[i]
   face[i]=(cname.startsWith('mouth')||cname.startsWith('jaw'))?T.MathUtils.clamp(T.MathUtils.lerp(faceA[i],faceB[i],faceT),0,1):heldL2[i]
  }
  if(frame.tongueA&&frame.tongueB)for(let k=0;k<4;k++)tongue4[k]=T.MathUtils.clamp(T.MathUtils.lerp(frame.tongueA[k],frame.tongueB[k],frame.t),0,1)
  else if(bf?.l3_organs?.tongue){
   const bt=bf.l3_organs.tongue
   tongue4[0]=T.MathUtils.clamp(bt.tongueTipUp,0,1);tongue4[1]=T.MathUtils.clamp(bt.tongueBladeArch,0,1)
   tongue4[2]=T.MathUtils.clamp(bt.tongueBackRetract,0,1);tongue4[3]=T.MathUtils.clamp(bt.tongueDrop,0,1)
  }
  multiRateStats.l3Updates++
  const i=meta.joints.indexOf('Head'),offset=51+4*i
  if(i>=0){
   headQuaternion.fromArray(frame.a,offset);headB.fromArray(frame.b,offset);headQuaternion.slerp(headB,frame.t).multiply(restHead)
   if(useMultiRate){
    const l1Bucket=Math.floor(frame.seconds*15)
    if(l1Bucket!==lastL1Bucket){l1KnotA.copy(poseRoot.quaternion);l1KnotB.copy(headQuaternion);lastL1Bucket=l1Bucket}
    const u=T.MathUtils.clamp((frame.seconds*15-l1Bucket),0,1)
    poseRoot.quaternion.copy(l1KnotA).slerp(l1KnotB,u*u*(3-2*u))
   }else poseRoot.quaternion.copy(headQuaternion)
   lastSpokenHead.copy(poseRoot.quaternion)
  }
  lastSpokenFace.set(face)
  const jawVal=channel('jawOpen')
  cognitiveState=jawVal>.26?'emphasizing':(jawVal<.045&&restraint>.45)?'thinking':'speaking'
 }else if(bf){
  for(let i=0;i<51;i++)face[i]=T.MathUtils.clamp(bf.l2_face[i],0,1)
  const bt=bf.l3_organs.tongue
  tongue4[0]=T.MathUtils.clamp(bt.tongueTipUp,0,1);tongue4[1]=T.MathUtils.clamp(bt.tongueBladeArch,0,1)
  tongue4[2]=T.MathUtils.clamp(bt.tongueBackRetract,0,1);tongue4[3]=T.MathUtils.clamp(bt.tongueDrop,0,1)
  if(bf.l1_body?.Head){
   headQuaternion.fromArray(bf.l1_body.Head).multiply(restHead)
   poseRoot.quaternion.copy(headQuaternion)
  }
  const stg=bf.clock.stage,jawVal=channel('jawOpen')
  if(stg==='pre_speech')cognitiveState='neutral'
  else if(stg==='post_speech')cognitiveState='yielding'
  else if(stg==='speaking')cognitiveState=jawVal>.26?'emphasizing':(jawVal<.045&&restraint>.45)?'thinking':'speaking'
  else cognitiveState='listening'
  multiRateStats.l3Updates++
 }else if(!automation&&!settings.manual&&performanceTrack?.starting){
  // Pre-speech 300 ms biomechanical anticipation while TTS warms first audio chunk
  preSpeechTime+=dt;cognitiveState='thinking'
  const s=Math.min(1,preSpeechTime/.32),bell=Math.sin(Math.PI*Math.min(1,preSpeechTime/.55))
  face[meta.face.indexOf('jawOpen')]=(.030+.020*arousal)*s
  face[meta.face.indexOf('browInnerUp')]=(.022+.035*Math.max(restraint,.4*arousal))*bell
  if(restraint>.38){
   const p=.048*restraint*bell
   face[meta.face.indexOf('mouthPressLeft')]=p;face[meta.face.indexOf('mouthPressRight')]=p
  }
  poseRoot.quaternion.setFromAxisAngle(projTmp.set(1,0,0),(-.010*arousal+.012*restraint)*bell)
 }else if(!automation&&!settings.manual&&postSpeechHold>0){
  // Post-speech 650 ms turn-yielding hold & exhalation settle (no abrupt snap to zero)
  postSpeechHold=Math.max(0,postSpeechHold-dt);cognitiveState='yielding'
  const remain=postSpeechHold/.65,h=remain*remain*(3-2*remain),oralKeep=Math.pow(remain,3.2)
  for(let i=0;i<22;i++)face[i]=lastSpokenFace[i]*(.42*h)
  for(let i=22;i<51;i++)face[i]=lastSpokenFace[i]*oralKeep
  if(valence>.15){
   const sm=.042*valence*h
   face[meta.face.indexOf('mouthSmileLeft')]=Math.max(face[meta.face.indexOf('mouthSmileLeft')],sm)
   face[meta.face.indexOf('mouthSmileRight')]=Math.max(face[meta.face.indexOf('mouthSmileRight')],sm)
  }
  poseRoot.quaternion.set(0,0,0,1).slerp(lastSpokenHead,h)
 }else{
  poseRoot.quaternion.identity();lastL2Bucket=-1;lastL1Bucket=-1
 }
 if(settings.manual){face[meta.face.indexOf('jawOpen')]=settings.jaw;for(const side of ['Left','Right'])face[meta.face.indexOf('eyeBlink'+side)]=settings.blink;cognitiveState='neutral'}
 const bfOrg=bf?.l3_organs??null,bfAff=bf?.l0_affect??null
 rig.driveNasal?.(bfAff?.nasal_inhale)
 if(bfOrg){
  // Eyelid Authority Rule: l3_organs drives rig.eyes & rig.optics; zero l2_face eyeBlinkLeft/Right
  const bL=meta.face.indexOf('eyeBlinkLeft'),bR=meta.face.indexOf('eyeBlinkRight')
  if(bL>=0)face[bL]=0
  if(bR>=0)face[bR]=0
 }
 contentRoot.updateWorldMatrix(true,false);camera.getWorldPosition(targetInHead);contentRoot.worldToLocal(targetInHead)
 const bioTargetMm=bfOrg?.gaze_target_mm
 const states=rig.physiology.map((p,i)=>{
  const side=i?'Right':'Left'
  const bioBlink=bfOrg?T.MathUtils.clamp(i?bfOrg.upper_lid_r:bfOrg.upper_lid_l,0,1):undefined
  const blink=settings.manual?settings.blink:bfOrg?bioBlink:hasSpeech?channel('eyeBlink'+side):undefined
  const bioPupil=bfOrg&&settings.pupil===null?T.MathUtils.clamp(bfOrg.pupil_mm,1.8,8.5):undefined
  const targetMm=bfOrg&&Array.isArray(bioTargetMm)&&bioTargetMm.length===3&&bioTargetMm.every(Number.isFinite)?bioTargetMm:targetInHead.toArray()
  const state=p.step(dt,{target:targetMm,luminance:64*settings.exposure,arousal,restraint,cognitiveState,blinkOverride:blink,pupilOverride:settings.pupil??bioPupil})
  if(settings.manual){state.yaw=settings.gazeYaw;state.pitch=settings.gazePitch;state.blink=settings.blink}
  else if(bfOrg){
   const dir=i?bfOrg.right_eye_dir:bfOrg.left_eye_dir
   if(Array.isArray(dir)&&dir.length===3&&dir.every(Number.isFinite)&&(Math.abs(dir[0])>1e-5||Math.abs(dir[1])>1e-5)){
    state.yaw=Math.atan2(dir[0],dir[2]);state.pitch=Math.atan2(dir[1],Math.hypot(dir[0],dir[2]))
   }
   state.blink=bioBlink
   state.pupilDiameter=settings.pupil??T.MathUtils.clamp(bfOrg.pupil_mm,1.8,8.5)
  }else if(hasSpeech){
   state.yaw+=.42*(channel('eyeLookOut'+side)-channel('eyeLookIn'+side))*(i?-1:1);state.pitch+=.32*(channel('eyeLookUp'+side)-channel('eyeLookDown'+side))
   state.blink=channel('eyeBlink'+side)
  }
  if(settings.pupil!==null)state.pupilDiameter=settings.pupil
  return state
 })
 rig.eyes.beginFrame()
 let faceDirtyMask=0
 if(rig.v9){
  const eng=rig.v9.engine,idx=eng.idx
  const hasManualV9=settings.v9TmjDeg>0||settings.v9Smile>0||settings.v9Pucker>0||settings.v9Frown>0||settings.v9Brow>0
  const manualMuscles=hasManualV9?new Float32Array(43):null
  if(manualMuscles){
   const setP=(b,v)=>{if(idx[b+'_L']!==undefined)manualMuscles[idx[b+'_L']]=v;if(idx[b+'_R']!==undefined)manualMuscles[idx[b+'_R']]=v}
   if(settings.v9Smile>0){setP('zygomaticus_major',settings.v9Smile);setP('orbicularis_oculi_orbital',.65*settings.v9Smile)}
   if(settings.v9Pucker>0){setP('orbicularis_oris_upper',settings.v9Pucker);setP('orbicularis_oris_lower',settings.v9Pucker);setP('buccinator',.35*settings.v9Pucker)}
   if(settings.v9Frown>0){setP('corrugator_supercilii',settings.v9Frown);if(idx.procerus!==undefined)manualMuscles[idx.procerus]=.65*settings.v9Frown;setP('depressor_anguli_oris',.5*settings.v9Frown)}
   if(settings.v9Brow>0){setP('frontalis_medial',settings.v9Brow);setP('frontalis_lateral',.9*settings.v9Brow)}
   if(settings.v9TmjDeg>0&&idx.digastric_jaw_open!==undefined)manualMuscles[idx.digastric_jaw_open]=Math.min(1,settings.v9TmjDeg/22)
  }
  const manualTmj=(settings.v9TmjDeg>0||settings.manual&&settings.jaw>0)
   ?[((settings.v9TmjDeg>0?settings.v9TmjDeg:settings.jaw*28)*Math.PI)/180,0,0]:null
  const app=settings.v9Preset!=='live'
   ?(AFFECT_PRESETS[settings.v9Preset]?.appraisal??AFFECT_PRESETS.live.appraisal)
   :eng.appraisalFromPlan(plan)
  let nativeV9=null
  if(hasSpeech&&frame.v9A&&frame.v9B){
   nativeV9=rig.v9NativeBuf||(rig.v9NativeBuf=new Float32Array(46))
   for(let k=0;k<46;k++)nativeV9[k]=frame.v9A[k]+(frame.v9B[k]-frame.v9A[k])*frame.t
  }
  const stepOut=eng.step(dt,{appraisal:app,face51:(hasSpeech||bf)?face:null,faceNames:meta.face,nativeV9,manualMuscles,manualTmj,speechRefined:hasSpeech,bilabialSeal:bfOrg?.bilabial_seal??0})
  const apV9=rig.v9.apply(stepOut)
  oralAperture.value.set(apV9.halfWidthMm,Math.max(.25,apV9.halfHeightMm))
  skinMaterial.userData.v9Vasodilation.value=bfAff?bfAff.vasodilation:stepOut.autonomic.vasodilation
  if(eyeWetMaterial)eyeWetMaterial.roughness=T.MathUtils.clamp(.14-.08*(bfAff?bfAff.tear_wetness:stepOut.autonomic.tearSecretion),.04,.16)
  // Couple autonomic pupil drive directly into both eyes
  if(settings.pupil===null&&!bfOrg)for(const st of states)st.pupilDiameter=T.MathUtils.clamp(st.pupilDiameter+stepOut.autonomic.pupilDriveMm,2.1,6.8)
  const stV9=rig.v9.getStats()
  const tele=el('v9-telemetry')
  const modeTag=nativeV9?'V10 原生肌肉':`${stV9.resolution} (${stV9.nTets}tets)`
  if(tele)tele.textContent=`${modeTag} · MLP ${stV9.mlpMs}ms · 位移 ${stV9.maxDispMm}mm · 皱纹 ${stV9.peakWrinkle} · 血管 ${stV9.vasodilation>=0?'+':''}${stV9.vasodilation} · 拮抗 ${stV9.antagonism} · TMJ ${stV9.tmjDeg}°`
  faceDirtyMask=3
 }else{
  faceDirtyMask=rig.expressions.apply(face,{tongue:tongue4})
  if(bfAff)skinMaterial.userData.v9Vasodilation.value=bfAff.vasodilation
  const aperture=rig.expressions.getOralAperture()
  oralAperture.value.set(aperture.halfWidthMm,Math.max(.25,aperture.halfHeightMm))
 }
 const wet=bfOrg?T.MathUtils.clamp(.5*(bfOrg.tear_film+(bfAff?.tear_wetness??bfOrg.tear_film)),0,1):undefined
 rig.eyes.apply({blinkLeft:states[0].blink,blinkRight:states[1].blink,gazeYawLeft:states[0].yaw,gazeYawRight:states[1].yaw,gazePitchLeft:states[0].pitch,gazePitchRight:states[1].pitch,...(wet!==undefined?{meniscusWetnessLeft:wet,meniscusWetnessRight:wet}:{})})
 rig.normals.update({perioral:(faceDirtyMask&1)!==0,midface:(faceDirtyMask&2)!==0,eyes:true,blinkLeft:states[0].blink,blinkRight:states[1].blink})
 rig.optics.update({left:states[0],right:states[1]},rig.eyes.getLidProfile)
 if((faceDirtyMask&2)!==0||rig.v9)forceFull=true
 else pendingScissor=projectOrganScissor(true,(faceDirtyMask&1)!==0)
 dirty=true
}
function animate(now=performance.now()){
 requestAnimationFrame(animate);const dt=Math.max(0,Math.min(.05,(now-clock)/1000||1/60));clock=now
 if(settings.view!=='reference')orbit.update()
 if(!automation&&!settings.paused){
  const perfFrame=performanceTrack?.step(now)
  const activeFrame=perfFrame?(perfFrame.bioframe?perfFrame:(bioframeStats.connected&&latestBioFrame?{...perfFrame,bioframe:latestBioFrame}:perfFrame)):((!settings.manual&&latestBioFrame)?{bioframe:latestBioFrame}:null)
  animatePose(activeFrame,dt)
 }
 if(dirty)render()
}
el('speak').onclick=()=>{
 return performanceTrack?.start({text:el('line').value,history:el('history').value,model:meta?.default,affectPreset:settings.v9Preset}).catch(e=>performanceState({state:'error',error:e.message}))
}
el('stop').onclick=()=>{performanceTrack?.stop();settings.manual=false}
for(const [id,key] of [['blink','blink'],['jaw','jaw'],['gaze-x','gazeYaw'],['gaze-y','gazePitch']])el(id).oninput=e=>{settings[key]=+e.target.value;settings.manual=true;animatePose(null,1/60)}
el('pupil').oninput=e=>{settings.pupil=+e.target.value;animatePose(null,1/60)}
el('natural').onclick=()=>{settings.manual=false;settings.pupil=null}
if(el('v9-preset'))el('v9-preset').onchange=e=>{settings.v9Preset=e.target.value;dirty=true;forceFull=true}
for(const [id,key] of [['v9-tmj','v9TmjDeg'],['v9-smile','v9Smile'],['v9-pucker','v9Pucker'],['v9-frown','v9Frown'],['v9-brow','v9Brow']]){
 if(el(id))el(id).oninput=e=>{settings[key]=+e.target.value;animatePose(null,1/60);forceFull=true}
}
if(el('v9-strain-viz'))el('v9-strain-viz').onchange=e=>{settings.v9StrainViz=e.target.checked;applyMaterialSettings();dirty=true;forceFull=true}
if(el('v9-reset'))el('v9-reset').onclick=()=>{
 settings.v9Preset='live';settings.v9TmjDeg=0;settings.v9Smile=0;settings.v9Pucker=0;settings.v9Frown=0;settings.v9Brow=0;settings.v9StrainViz=false
 if(el('v9-preset'))el('v9-preset').value='live'
 for(const id of ['v9-tmj','v9-smile','v9-pucker','v9-frown','v9-brow'])if(el(id))el(id).value='0'
 if(el('v9-strain-viz'))el('v9-strain-viz').checked=false
 rig?.v9?.reset();applyMaterialSettings();animatePose(null,1/60);forceFull=true
}
window.headStudy={get ready(){return ready&&!identityLoading},scene,camera,renderer,settings,pipeline,render,view,loadIdentity,
 async set(values){
  const {identity,view:which,...rest}=values,navigation=viewRequest
  Object.assign(settings,rest);applyMaterialSettings();illuminate();dirty=true;forceFull=true
  if(identity!==undefined&&!await loadIdentity(identity))return false
  if(which!==undefined&&navigation===viewRequest)await view(which)
  if('hair' in rest)await showHair()
  if(rig&&('manual' in rest||'blink' in rest||'jaw' in rest||'gazeYaw' in rest||'gazePitch' in rest||'pupil' in rest||'v9Preset' in rest||'v9TmjDeg' in rest||'v9Smile' in rest||'v9Pucker' in rest||'v9Frown' in rest||'v9Brow' in rest||'v9StrainViz' in rest))animatePose(null,1/30)
  forceFull=true;render();return true
 },
 setV9(opts={}){
  Object.assign(settings,opts);applyMaterialSettings()
  const steps=opts.settleSteps??24
  for(let i=0;i<steps;i++)animatePose(null,1/30)
  forceFull=true;render();return rig?.v9?.getStats()??null
 },
 cameraData(){scene.updateMatrixWorld(true);camera.updateMatrixWorld();return{width:renderer.domElement.width,height:renderer.domElement.height,projectionMatrix:camera.projectionMatrix.toArray(),cameraWorld:camera.matrixWorld.toArray(),modelWorld:model.matrixWorld.toArray(),viewOffset:camera.view?{...camera.view}:null,settings:{...settings},units:'mm'}},
 get model(){return model},get hair(){return hairModel},get rig(){return rig},get performance(){return performanceTrack},
 setAutomation(value){automation=!!value;forceFull=true},step(dt=1/60){animatePose(null,dt);forceFull=automation||forceFull;render()},
 snapshot(){return{settings:{...settings},face:Array.from(face),tongue:Array.from(tongue4),bioframe:{...bioframeStats},v9:rig?.v9?.getStats()??null,performance:performanceTrack?.getStats(),multiRate:{...multiRateStats,pipeline:pipeline.getStats()},eyes:rig?.eyes.getStats(),faceRig:rig?.expressions.getStats(),normals:rig?.normals.getStats(),optics:rig?.optics.getStats(),physiology:rig?.physiology.map(p=>p.getState()),textures:Object.fromEntries([...maps].map(([path,map])=>[path,map.userData]))}}}
window.headStage=window.headStudy
try{
 document.querySelector('[data-view="reference"]').disabled=true
 const infoInit=await variants().catch(()=>({}))
 const params=new URLSearchParams(location.search)
 const reqId=params.get('identity')
 const initial=reqId?reqId:(infoInit?.v9SoftTissue?'v9':'fitted')
 let fallback
 try{await loadIdentity(initial)}catch(error){
  if(initial==='source')throw error
  await loadIdentity(infoInit?.fittedV8?'fitted':'source');fallback=error
 }
 await view('face')
 if(params.get('view')==='reference')await view('reference')
 resize();illuminate();render();animate()
 if(fallback)el('status').textContent='已显示扫描基准 · '+fallback.message
}catch(error){el('status').textContent='载入失败：'+error.message;throw error}
