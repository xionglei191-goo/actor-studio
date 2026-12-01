import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {createEyeRenderer} from './ocular/render-pipeline.js'

const el=id=>document.getElementById(id),stage=el('stage')
const renderer=new T.WebGLRenderer({canvas:el('canvas'),antialias:true,powerPreference:'high-performance',preserveDrawingBuffer:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.toneMapping=T.ACESFilmicToneMapping
renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap
const scene=new T.Scene();scene.background=new T.Color('#30383b')
const camera=new T.PerspectiveCamera(28,1,2,1800),orbit=new OrbitControls(camera,renderer.domElement)
orbit.enableDamping=true;orbit.target.set(0,-35,0);orbit.minDistance=90;orbit.maxDistance=1100
const room=new RoomEnvironment(),pmrem=new T.PMREMGenerator(renderer),environment=pmrem.fromScene(room,.03)
scene.environment=environment.texture;scene.environmentIntensity=.32;room.dispose();pmrem.dispose()
const key=new T.DirectionalLight('#fff1e4',2.2),fill=new T.DirectionalLight('#dce8ff',.65),hemi=new T.HemisphereLight('#d5dfdd','#44362c',.35)
key.castShadow=true;key.shadow.mapSize.set(4096,4096);Object.assign(key.shadow.camera,{left:-180,right:180,top:170,bottom:-200,near:1,far:1000});key.shadow.bias=-.00002;key.shadow.normalBias=.08
fill.position.set(200,80,260);scene.add(key,key.target,fill,hemi)
const pipeline=createEyeRenderer(renderer,scene,camera),settings={view:'face',identity:'source',angle:-38,exposure:1,diffusion:true,normal:true,identityColor:true,hair:true}
let model=null,hairModel=null,dirty=true,ready=false,skinMaterial=null,identityFit=null
let identityRequest=0,identityLoading=false,viewRequest=0,variantsRequest,available,cameraRequest,appearanceRequest,hairRequest,materialsRequest
const loader=new T.TextureLoader(),maps=new Map()
async function json(url){
 const response=await fetch(url)
 if(!response.ok)throw Error(`载入 ${url} 失败（${response.status}）`)
 return response.json()
}
function variants(){
 return variantsRequest??=json('/variants').then(info=>{
  available=info
  el('identity').options[1].disabled=!info.fitted
  document.querySelector('[data-view="reference"]').disabled=!info.referenceCamera
  return info
 }).catch(error=>{variantsRequest=null;throw error})
}
function calibration(){
 return cameraRequest??=json('/assets/runtime/identity-fit.json').then(info=>identityFit=info)
  .catch(error=>{cameraRequest=null;throw error})
}
async function texture(path,color=false){
 if(maps.has(path))return maps.get(path)
 const map=await loader.loadAsync('/assets/Textures/JPG/'+path);map.flipY=false;map.colorSpace=color?T.SRGBColorSpace:T.NoColorSpace;map.anisotropy=8;maps.set(path,map);return map
}
function skinShader(material){
 const capture={value:0};material.userData.diffusionCapture=capture
 material.userData.identityStrength={value:0}
 material.userData.portraitColor={value:material.map}
 material.userData.portraitGlobalTint={value:new T.Vector3(1,1,1)}
 material.customProgramCacheKey=()=>'scan-head-diffuse-chroma-v3'
 material.onBeforeCompile=shader=>{
  shader.uniforms.skinCapture=capture;shader.uniforms.portraitColor=material.userData.portraitColor;shader.uniforms.portraitStrength=material.userData.identityStrength
  shader.uniforms.portraitGlobalTint=material.userData.portraitGlobalTint
  shader.vertexShader='attribute vec2 portraitUv; attribute float portraitWeight; varying vec2 vPortraitUV; varying float vPortraitWeight;\n'+shader.vertexShader
  shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvPortraitUV=portraitUv;vPortraitWeight=portraitWeight;')
  shader.fragmentShader='uniform float skinCapture; uniform sampler2D portraitColor; uniform float portraitStrength; uniform vec3 portraitGlobalTint; varying vec2 vPortraitUV; varying float vPortraitWeight;\n'+shader.fragmentShader
  shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
   vec3 targetSample=textureLod(portraitColor,clamp(vPortraitUV,0.,1.),2.5).rgb;
   float targetY=max(.015,dot(targetSample,vec3(.2126,.7152,.0722)));
   vec3 globalTint=mix(vec3(1.),portraitGlobalTint,portraitStrength);
   diffuseColor.rgb*=globalTint;
   vec3 donorBroad=max(vec3(.01),textureLod(map,vMapUv,6.).rgb*globalTint);
   float donorY=dot(donorBroad,vec3(.2126,.7152,.0722));
   // A portrait supplies regional chromatic appearance under its own light.
   // Do not bake its nose, orbit or lip shadows into the moving 3D material.
   vec3 pigmentDetail=pow(clamp(diffuseColor.rgb/donorBroad,vec3(.5),vec3(1.8)),vec3(.35));
   vec3 targetAlbedo=targetSample/targetY*donorY*pigmentDetail;
   diffuseColor.rgb=mix(diffuseColor.rgb,targetAlbedo,clamp(vPortraitWeight*portraitStrength,0.,1.));
  `)
  shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`if(skinCapture>.5){outgoingLight=reflectedLight.directDiffuse+reflectedLight.indirectDiffuse;diffuseColor.a=1.;}\n#include <opaque_fragment>`)
 }
 return material
}
async function materials(){
 const [color,normal,rough,spec,eyeColor,eyeNormal,eyeRough]=await Promise.all([
  texture('Face/Face_Albedo.jpg',true),texture('Face/Face_Normal.jpg'),texture('Face/Face_Roughness.jpg'),texture('Face/Face_Specular.jpg'),
  texture('Eyes/Eyes_Balls_Diffuse.jpg',true),texture('Eyes/Eyes_Balls_Normals.jpg'),texture('Eyes/Eyes_Balls_Roughness.jpg')])
 skinMaterial=skinShader(new T.MeshPhysicalMaterial({map:color,normalMap:normal,normalScale:new T.Vector2(1,1),roughnessMap:rough,roughness:.85,
  specularColorMap:spec,specularIntensity:1,ior:1.45,clearcoat:.04,clearcoatRoughness:.3}))
 skinMaterial.name='Scan skin, separate albedo normal roughness specular';skinMaterial.userData.sourceNormal=normal
 return {skin:skinMaterial,eye:new T.MeshPhysicalMaterial({map:eyeColor,normalMap:eyeNormal,normalScale:new T.Vector2(.6,.6),roughnessMap:eyeRough,roughness:.8,ior:1.38,specularIntensity:.7}),
  hair:new T.MeshPhysicalMaterial({color:'#382b23',roughness:.51,ior:1.55,specularIntensity:.35}),
  // The supplied lens is an artist-built surface, not our calibrated optical
  // shell. Preserve its thin reflective layer without screen-space refraction.
  lens:new T.MeshPhysicalMaterial({color:0x000000,roughness:.064,transparent:true,blending:T.AdditiveBlending,ior:1.376,specularIntensity:1,depthWrite:false}),
  water:new T.MeshPhysicalMaterial({color:0x000000,roughness:.12,transparent:true,blending:T.AdditiveBlending,depthWrite:false,ior:1.336}),
  teeth:new T.MeshPhysicalMaterial({color:'#e1d9c5',roughness:.32,ior:1.5}),mouth:new T.MeshPhysicalMaterial({color:'#8b3f42',roughness:.44})}
}
function fittedAppearance(){
 return appearanceRequest??=Promise.all([loader.loadAsync('/assets/runtime/identity-reference.png'),
  json('/assets/runtime/identity-color.json'),calibration()]).then(([portrait,colorFit])=>{
   portrait.flipY=false;portrait.colorSpace=T.SRGBColorSpace;portrait.anisotropy=8
   skinMaterial.userData.portraitColor.value=portrait
   skinMaterial.userData.portraitGlobalTint.value.fromArray(colorFit.globalChromaRatio)
  }).catch(error=>{appearanceRequest=null;throw error})
}
async function showHair(){
 if(settings.identity!=='fitted'||!settings.hair||!available?.hair)return
 try{
  hairRequest??=new GLTFLoader().loadAsync('/assets/runtime/identity-hair.glb').then(gltf=>{
   hairModel=gltf.scene;hairModel.visible=false
   hairModel.traverse(o=>{if(o.isMesh){o.castShadow=true;o.receiveShadow=true}})
   scene.add(hairModel)
  }).catch(error=>{hairRequest=null;throw error})
  await hairRequest;applyMaterialSettings();dirty=true
 }catch(error){if(settings.identity==='fitted'&&settings.hair)el('status').textContent='发型暂时无法载入 · '+error.message}
}
function disposeHead(object){object?.traverse(o=>o.geometry?.dispose())}
async function loadIdentity(which){
 if(!['source','fitted'].includes(which))throw Error('无此人物形状：'+which)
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
 if(which==='fitted'){
  if(!(await variants()).fitted)throw Error('参考人物拟合资源尚未就绪')
  if(request!==identityRequest)return false
  await fittedAppearance()
  if(request!==identityRequest)return false
 }
 const file=which==='fitted'?'identity-fitted-head.glb':'source-head.glb'
 const gltf=await new GLTFLoader().loadAsync('/assets/runtime/'+file)
 if(request!==identityRequest){disposeHead(gltf.scene);return false}
 const next=gltf.scene
 next.traverse(o=>{
  if(!o.isMesh)return
  const name=o.name.replaceAll('_',' ')
  if(name==='Head'){
   const geometry=o.geometry,count=geometry.attributes.position.count
   geometry.setAttribute('portraitUv',geometry.getAttribute('uv1')??new T.Float32BufferAttribute(new Float32Array(count*2),2))
   geometry.setAttribute('portraitWeight',geometry.getAttribute('_portrait_weight')??new T.Float32BufferAttribute(new Float32Array(count),1))
  }
  o.material=name==='Head'?mats.skin:name.startsWith('Realtime')?mats.eye:name.startsWith('Lens')?mats.lens:name==='Eye Wet'?mats.water:
   name==='Brows'||name==='Lashes'?mats.hair:name==='Teeth'?mats.teeth:mats.mouth
  o.castShadow=!name.startsWith('Lens')&&name!=='Eye Wet';o.receiveShadow=true
 })
 if(model){scene.remove(model);disposeHead(model)}
 model=next;scene.add(model)
 settings.identity=which;el('identity').value=which;applyMaterialSettings();el('identity-color').disabled=which!=='fitted'
 el('model-note').textContent=which==='fitted'?'脸形、区域色度与发型正在对应参考人物；深度和未见区域仍来自扫描先验。当前为静态形体候选。':'扫描基准用于检查真实组织、材质和光照。当前尚不是指定人物。'
 ready=true;el('status').textContent='可旋转 · 本地实时';dirty=true;pipeline.reset()
 await showHair();return request===identityRequest
 }catch(error){
  if(request!==identityRequest)return false
  el('identity').value=settings.identity;el('status').textContent='载入失败 · '+error.message
  throw error
 }finally{if(request===identityRequest)identityLoading=false}
}
function illuminate(){const a=settings.angle*Math.PI/180;key.position.set(350*Math.sin(a),190,350*Math.cos(a));key.target.position.set(0,-20,0);dirty=true}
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
function resize(){renderer.setSize(stage.clientWidth,stage.clientHeight,false);camera.aspect=stage.clientWidth/stage.clientHeight;if(settings.view==='reference')referenceCamera();else camera.updateProjectionMatrix();dirty=true}
function applyMaterialSettings(){
 if(!skinMaterial)return
 skinMaterial.userData.identityStrength.value=settings.identity==='fitted'&&settings.identityColor?1:0
 const normal=settings.normal?skinMaterial.userData.sourceNormal:null
 if(skinMaterial.normalMap!==normal){skinMaterial.normalMap=normal;skinMaterial.needsUpdate=true}
 if(hairModel)hairModel.visible=settings.identity==='fitted'&&settings.hair
 el('hair').disabled=settings.identity!=='fitted'||!available?.hair
 el('hair').checked=settings.hair&&(settings.identity!=='fitted'||!!available?.hair)
}
function render(){if(!ready)return;renderer.toneMappingExposure=settings.exposure;pipeline.render({skinDiffusion:settings.diffusion});dirty=false}
orbit.addEventListener('change',()=>dirty=true);new ResizeObserver(resize).observe(stage)
for(const button of document.querySelectorAll('[data-view]'))button.onclick=()=>view(button.dataset.view)
el('angle').oninput=e=>{settings.angle=+e.target.value;illuminate()};el('exposure').oninput=e=>{settings.exposure=+e.target.value;dirty=true}
el('diffusion').onchange=e=>{settings.diffusion=e.target.checked;dirty=true}
el('normal').onchange=e=>{settings.normal=e.target.checked;applyMaterialSettings();dirty=true}
el('identity-color').onchange=e=>{settings.identityColor=e.target.checked;applyMaterialSettings();dirty=true}
el('hair').onchange=e=>{settings.hair=e.target.checked;applyMaterialSettings();dirty=true;void showHair()}
el('identity').onchange=e=>{void loadIdentity(e.target.value).catch(()=>{})}
function animate(){requestAnimationFrame(animate);if(settings.view!=='reference')orbit.update();if(dirty)render()}
window.headStudy={get ready(){return ready&&!identityLoading},scene,camera,renderer,settings,pipeline,render,view,loadIdentity,
 async set(values){
  const {identity,view:which,...rest}=values,navigation=viewRequest
  Object.assign(settings,rest);applyMaterialSettings();illuminate();dirty=true
  if(identity!==undefined&&!await loadIdentity(identity))return false
  if(which!==undefined&&navigation===viewRequest)await view(which)
  if('hair' in rest)await showHair()
  render();return true
 },
 cameraData(){scene.updateMatrixWorld(true);camera.updateMatrixWorld();return{width:renderer.domElement.width,height:renderer.domElement.height,projectionMatrix:camera.projectionMatrix.toArray(),cameraWorld:camera.matrixWorld.toArray(),modelWorld:model.matrixWorld.toArray(),viewOffset:camera.view?{...camera.view}:null,settings:{...settings},units:'mm'}},
 get model(){return model},get hair(){return hairModel}}
try{
 document.querySelector('[data-view="reference"]').disabled=true
 void variants().catch(()=>{})
 const params=new URLSearchParams(location.search),initial=params.get('identity')==='fitted'?'fitted':'source'
 let fallback
 try{await loadIdentity(initial)}catch(error){
  if(initial==='source')throw error
  await loadIdentity('source');fallback=error
 }
 await view('face')
 if(params.get('view')==='reference')await view('reference')
 resize();illuminate();render();animate()
 if(fallback)el('status').textContent='已显示扫描基准 · '+fallback.message
}catch(error){el('status').textContent='载入失败：'+error.message;throw error}
