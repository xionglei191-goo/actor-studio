import {createOpticalEye,corneaSag} from '../ocular/optics.js'

// Soften rectangular studio panel reflection into a rounded-corner diffused softbox
// and blend peripheral iris root translucently into the underlying PBR sclera limbus.
const SOFT_BOX_GLSL=`float box(vec3 p,vec3 r,vec3 c,vec3 x,vec3 y,vec2 size){
  vec3 n=normalize(cross(x,y)); float div=dot(r,n);
  if(div<.035)return 0.0;
  float hit=dot(c-p,n)/div; if(hit<=0.0)return 0.0;
  vec3 w=p+r*hit-c;vec2 xy=vec2(dot(w,x),dot(w,y));
  float minHalf=min(size.x,size.y)*.5, corner=minHalf*.42;
  vec2 q=abs(xy)-(size*.5-vec2(corner));
  float sdf=length(max(q,0.0))+min(max(q.x,q.y),0.0)-corner;
  float aa=max(length(fwidth(xy))*1.35,minHalf*.24);
  float core=1.0-smoothstep(-aa*.85,aa*1.18,sdf);
  float halo=exp(-max(0.0,sdf+aa*.30)/max(.5,minHalf*.46));
  vec2 u=xy/max(vec2(1.0),size*.5);
  float falloff=clamp(1.0-.18*dot(u,u),.72,1.0)*(.88+.12*clamp(.5-xy.y/max(1.0,size.y),0.0,1.0));
  return (core*.86+halo*.15)*falloff;
}`

function resolveKappa(side,measured,lensInfo){
 if(Array.isArray(lensInfo.opticalAxisAnglesRad)&&lensInfo.opticalAxisAnglesRad.length>=2){
  return lensInfo.opticalAxisAnglesRad
 }
 const sc=measured.posteriorSphereCenter??measured.aabbCenter
 const apex=lensInfo.anteriorMaxZPoint??null
 if(apex){
  const dx=apex[0]-sc[0],dy=apex[1]-sc[1],dz=Math.max(12,apex[2]-sc[2])
  return [Math.max(-.11,Math.min(.11,Math.atan2(dx,dz))),Math.max(-.035,Math.min(.035,Math.atan2(dy,Math.hypot(dx,dz))))]
 }
 return [side==='Left'?.068:-.068,.006]
}

// The private donor has a different globe scale from the independent organ.
// Rebuild the visible cap and its ray equations together, in measured mesh units.
export function attachScanOpticsV6(T,model,audit){
 model.updateMatrixWorld(true)
 const inverse=new T.Matrix4().copy(model.matrixWorld).invert(),eyes=[]
 const key={keyPosition:[-220,190,280],keyTarget:[0,-20,0],keySize:[135,96],keyIntensity:2.15,
  fillPosition:[200,80,260],fillTarget:[0,-20,0],fillSize:[185,185],fillIntensity:.65,environmentIntensity:.32}
 for(const side of ['Left','Right']){
  const original=model.getObjectByName('Realtime_Eyeball_'+side),lens=model.getObjectByName('Lens_'+side)
  if(!original||!lens)throw Error('Missing source eye '+side)
  const measured=audit[side]['Realtime Eyeball '+side],lensInfo=audit[side]['Lens '+side]
  const center=new T.Vector3().fromArray(measured.aabbCenter),sphereCenter=new T.Vector3().fromArray(measured.posteriorSphereCenter).sub(center)
  const radius=measured.posteriorSphereRadius,limbus=5.8,apex=lensInfo.bounds[1][2]-center.z
  const limbusZ=sphereCenter.z+Math.sqrt(radius*radius-limbus*limbus),sag=apex-limbusZ,q=-.26
  const frontRadius=(limbus*limbus+(1+q)*sag*sag)/(2*sag),backRadius=frontRadius-.8
  const [kappaYaw,kappaPitch]=resolveKappa(side,measured,lensInfo)
  const apexPivot=Math.sqrt(radius*radius-limbus*limbus)+sag,limbusPivot=apexPivot-sag
  const uvCenter=Array.isArray(measured.donorIrisUvCenter)?new T.Vector2().fromArray(measured.donorIrisUvCenter):new T.Vector2(.5,.5)

  const group=new T.Group();group.name='Animated optical globe '+side;group.position.copy(center);model.add(group)
  const corneaPivot=new T.Group();corneaPivot.name='Corneal optical axis '+side
  corneaPivot.position.copy(sphereCenter)
  corneaPivot.rotation.set(-kappaPitch,kappaYaw,0,'YXZ')
  corneaPivot.updateMatrix()
  const toOpticalMat=new T.Matrix3().setFromMatrix4(new T.Matrix4().copy(corneaPivot.matrix).invert())

  const geometry=original.geometry.clone().applyMatrix4(new T.Matrix4().multiplyMatrices(inverse,original.matrixWorld)).translate(-center.x,-center.y,-center.z)
  const p=geometry.attributes.position,relV=new T.Vector3()
  for(let i=0;i<p.count;i++){
   relV.set(p.getX(i)-sphereCenter.x,p.getY(i)-sphereCenter.y,p.getZ(i)-sphereCenter.z).applyMatrix3(toOpticalMat)
   const r=Math.hypot(relV.x,relV.y)
   if(relV.z<0||r>=10.6)continue
   const t=T.MathUtils.smoothstep(r,8.4,10.6),sphLen=Math.hypot(relV.x,relV.y,relV.z)
   if(sphLen>1e-6){
    const sx=sphereCenter.x+(p.getX(i)-sphereCenter.x)*(radius/sphLen)
    const sy=sphereCenter.y+(p.getY(i)-sphereCenter.y)*(radius/sphLen)
    const sz=sphereCenter.z+(p.getZ(i)-sphereCenter.z)*(radius/sphLen)
    p.setXYZ(i,T.MathUtils.lerp(sx,p.getX(i),t),T.MathUtils.lerp(sy,p.getY(i),t),T.MathUtils.lerp(sz,p.getZ(i),t))
   }
  }
  geometry.computeVertexNormals();geometry.computeBoundingSphere()

  const optics=createOpticalEye(T,{seed:side==='Left'?7293:9301,pigment:'brown',melanin:.90,amber:.35,quality:'medium'})
  const cap=optics.group.children.find(x=>x.isMesh),un=cap.material.uniforms
  un.uApex.value=apexPivot;un.uBackApex.value=apexPivot-.52;un.uIrisZ.value=apexPivot-.52-2.9;un.uLidDepth.value=apexPivot+.2

  const scleraEyeToHead={value:new T.Matrix3()},viewToHead={value:new T.Matrix3()},viewTransform=new T.Matrix4()
  const mat=original.material.clone();mat.name='Scan sclera with separate anterior optics';mat.roughness=.34;mat.normalMap=null
  mat.customProgramCacheKey=()=>'scan-sclera-lid-occlusion-v7'
  mat.onBeforeCompile=shader=>{
   Object.assign(shader.uniforms,{
    scanUpper:un.uUpper,scanLower:un.uLower,scanEyeToHead:scleraEyeToHead,scanLidDepth:{value:apex+.2},
    scanViewToHead:viewToHead,scanSphereCenter:{value:sphereCenter.clone()},scanToOptical:{value:toOpticalMat.clone()},
    scanUvCenter:{value:uvCenter.clone()}
   })
   shader.vertexShader='varying vec3 scanEyeP;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nscanEyeP=position;')
   shader.fragmentShader=`varying vec3 scanEyeP;
    uniform vec2 scanUpper[17],scanLower[17],scanUvCenter;
    uniform vec3 scanSphereCenter;
    uniform mat3 scanEyeToHead,scanViewToHead,scanToOptical;uniform float scanLidDepth;
    float scanLidHeight(vec2 lid[17],float x){
     float v=lid[0].y;
     for(int j=0;j<16;j++){
      float f=clamp((x-lid[j].x)/max(.001,lid[j+1].x-lid[j].x),0.,1.);
      v=mix(v,mix(lid[j].y,lid[j+1].y,f),step(lid[j].x,x));
     }return v;
    }
    float scanLightVisibility(vec3 direction){
     vec3 p=scanEyeToHead*scanEyeP,l=normalize(scanViewToHead*direction);
     float gap=max(0.,scanLidDepth-p.z),feather=.65+.14*gap;
     vec3 hit=p+l*clamp(gap/max(.12,l.z),0.,12.);
     float up=scanLidHeight(scanUpper,hit.x),lo=scanLidHeight(scanLower,hit.x);
     return smoothstep(lo-feather,lo+feather,hit.y)*(1.-smoothstep(up-feather,up+feather,hit.y));
    }
    float scanAmbientVisibility(){
     vec3 p=scanEyeToHead*scanEyeP;
     float d=min(scanLidHeight(scanUpper,p.x)-p.y,p.y-scanLidHeight(scanLower,p.x));
     return mix(.28,1.,smoothstep(-.3,2.8,d));
    }
   \n`+shader.fragmentShader
   // Remap inner donor UV radially into the donor's own clean warm-white episcleral ring
   // so no donor iris/grey halo or flat constant RGB ring ever appears on the sclera.
   shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',`
    #ifdef USE_MAP
     vec2 scanUvOff=vMapUv-scanUvCenter;
     float scanUvR=length(scanUvOff);
     vec2 scanUvDir=scanUvR>1e-5?scanUvOff/scanUvR:vec2(1.,0.);
     float cleanUvR=mix(.190+.038*smoothstep(.04,.228,scanUvR),scanUvR,smoothstep(.182,.228,scanUvR));
     vec4 sampledDiffuseColor=texture2D(map,scanUvCenter+scanUvDir*cleanUvR);
     diffuseColor*=sampledDiffuseColor;
    #endif`)
   shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
    vec3 scanOptP=scanToOptical*(scanEyeP-scanSphereCenter);
    float scanR=length(scanOptP.xy);
    if(scanOptP.z>0. && scanR<5.18)discard;
    float episclera=smoothstep(9.8,6.0,scanR)*step(4.,scanOptP.z);
    diffuseColor.rgb*=mix(vec3(1.),vec3(1.015,1.008,1.002),episclera);
    float limbalInner=(1.-smoothstep(5.18,5.72,scanR))*step(4.,scanOptP.z);
    float limbalRing=smoothstep(5.18,5.58,scanR)*(1.-smoothstep(5.68,6.42,scanR))*step(4.,scanOptP.z);
    diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.048,.035,.028),.72*limbalInner+.24*limbalRing);`)
   shader.fragmentShader=shader.fragmentShader.replace('#include <lights_fragment_begin>',T.ShaderChunk.lights_fragment_begin.replace('getDirectionalLightInfo( directionalLight, directLight );','getDirectionalLightInfo( directionalLight, directLight );\ndirectLight.color *= scanLightVisibility(directLight.direction);'))
   shader.fragmentShader=shader.fragmentShader.replace('#include <aomap_fragment>','#include <aomap_fragment>\nfloat scanAO=scanAmbientVisibility();reflectedLight.indirectDiffuse*=scanAO;reflectedLight.indirectSpecular*=scanAO;')
  }
  const sclera=new T.Mesh(geometry,mat);sclera.name='Calibrated sclera '+side;sclera.castShadow=true;sclera.receiveShadow=false;group.add(sclera)
  sclera.onBeforeRender=(_renderer,_scene,camera)=>{
   viewTransform.copy(model.matrixWorld).invert().multiply(camera.matrixWorld)
   viewToHead.value.setFromMatrix4(viewTransform)
  }

  const capP=cap.geometry.attributes.position,capN=cap.geometry.attributes.normal
  for(let i=0;i<capP.count;i++){
   const x=capP.getX(i),y=capP.getY(i),r=Math.hypot(x,y),depth=corneaSag(r,frontRadius,q),nz=frontRadius-(1+q)*depth,n=Math.hypot(r,nz)
   capP.setZ(i,apexPivot-depth);capN.setXYZ(i,x/n,y/n,nz/n)
  }
  capP.needsUpdate=true;capN.needsUpdate=true;cap.geometry.computeBoundingSphere()

  let frag=cap.material.fragmentShader
  frag=frag.replace(/float box\(vec3 p[\s\S]*?\n\}/,SOFT_BOX_GLSL)
  frag=frag.replace('finish=1.0-.77*smoothstep(.80,1.025,length(p.xy)/IR);','finish=1.0-.46*smoothstep(.83,1.03,length(p.xy)/IR);')
  frag=frag.replace(
   'gl_FragColor=vec4(eyeColor*(1.0-fr)+reflectedLight*fr,1.0);',
   `float limbalAlpha=1.0-smoothstep(5.26,5.79,length(eyePoint.xy));
    float outAlpha=clamp(limbalAlpha+fr*(1.0-limbalAlpha),0.001,1.0);
    vec3 outRgb=(eyeColor*(1.0-fr)*limbalAlpha+reflectedLight*fr)/outAlpha;
    gl_FragColor=vec4(outRgb,outAlpha);`
  )
  frag=frag.replaceAll('7.8',frontRadius.toFixed(9)).replaceAll('6.8',backRadius.toFixed(9))
  cap.material.fragmentShader=frag
  cap.material.transparent=true
  cap.material.depthWrite=true
  cap.renderOrder=-1
  cap.material.needsUpdate=true

  corneaPivot.add(optics.group)
  group.add(corneaPivot)
  const before={eye:original.visible,lens:lens.visible};original.visible=false;lens.visible=false
  const rotGaze=new T.Matrix4(),rotKappa=new T.Matrix4().makeRotationFromEuler(new T.Euler(-kappaPitch,kappaYaw,0,'YXZ')),euler=new T.Euler(0,0,0,'YXZ')
  eyes.push({side,group,corneaPivot,optics,un,scleraEyeToHead,rotGaze,rotKappa,euler,original,lens,before,sclera,geometry,mat,center,
   parameters:{center:center.toArray(),sphereCenter:sphereCenter.toArray(),radius,limbus,apex,limbusZ,limbusPivot,frontRadius,backRadius,corneaThickness:.52,kappaYaw,kappaPitch}})
 }
 function update(p={},profiles){
  for(const e of eyes){
   const side=e.side.toLowerCase(),state=p[side]??p,yaw=state.yaw??state.gazeYaw??0,pitch=state.pitch??state.gazePitch??0
   e.group.rotation.set(-pitch,yaw,0,'YXZ')
   const profile=profiles?.(side,17)
   e.optics.setPose({pupilDiameter:state.pupilDiameter??3.4,blink:state.blink??0,gazeYaw:yaw,gazePitch:pitch,
    profilesArePosed:true,...(profile?{upperLid:profile.map(r=>[r.x,r.upper]),lowerLid:profile.map(r=>[r.x,r.lower])}:{})})
   e.rotGaze.makeRotationFromEuler(e.euler.set(-pitch,yaw,0,'YXZ'))
   e.scleraEyeToHead.value.setFromMatrix4(e.rotGaze)
   e.rotGaze.multiply(e.rotKappa)
   e.un.uEyeToHead.value.setFromMatrix4(e.rotGaze)
  }
 }
 function setLighting(values){Object.assign(key,values);for(const e of eyes)e.optics.setLighting(key)}
 setLighting({});update()
 return{eyes,update,setLighting,getStats:()=>eyes.map(e=>({side:e.side,parameters:e.parameters,optics:{...e.optics.getStats(),frontApex:e.parameters.apex,backApex:e.parameters.apex-.52,limbusZ:e.parameters.limbusZ,geometry:{...e.optics.getStats().geometry,globeRadius:e.parameters.radius,frontRadius:e.parameters.frontRadius,backRadius:e.parameters.backRadius}}})),
  dispose(){for(const e of eyes){e.original.visible=e.before.eye;e.lens.visible=e.before.lens;e.group.removeFromParent();e.optics.dispose();e.geometry.dispose();e.mat.dispose()}}}
}
