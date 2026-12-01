import * as THREE from 'three'

// Two refracting spherical boundaries, followed by a procedural iris height field.
// This is our own renderer. The reference project's code is not bundled here.
const optics = /* glsl */`
uniform mat4 eyeFromView;
uniform vec3 corneaFrontCenter;
uniform vec3 corneaBackCenter;
uniform vec3 irisPigment;
uniform vec3 eyeKeyDirection;
uniform float corneaBackRadius;
uniform float corneaFrontRadius;
uniform float irisPlaneZ;
uniform float irisRadius;
uniform float pupilRadius;
uniform float corneaIndex;
uniform float aqueousIndex;
uniform float eyeKeyPower;
uniform float irisPeripheralSag;
uniform float irisSagStart;
uniform vec2 eyeUpperLid[21];
uniform vec2 eyeLowerLid[21];
uniform mat3 eyeToHead;
uniform vec3 eyeHeadLight;
uniform float eyeLidZ;
uniform float eyeBlink;

float lidHeight(vec2 profile[21],float x) {
  float y=profile[0].y;
  for(int i=0;i<20;i++){
    float t=clamp((x-profile[i].x)/max(.000001,profile[i+1].x-profile[i].x),0.0,1.0);
    if(x>=profile[i].x)y=mix(profile[i].y,profile[i+1].y,t);
  }
  return y;
}
float eyeLidVisibility(vec3 p) {
  vec3 headPoint=eyeToHead*p;
  vec3 lightHit=headPoint+eyeHeadLight*max(0.0,(eyeLidZ-headPoint.z)/max(.12,eyeHeadLight.z));
  float upper=lidHeight(eyeUpperLid,lightHit.x),lower=lidHeight(eyeLowerLid,lightHit.x);
  upper=mix(upper,lower,eyeBlink);
  float upperShadow=1.0-smoothstep(upper-.0010,upper+.00045,lightHit.y);
  float lowerShadow=smoothstep(lower-.00035,lower+.0008,lightHit.y);
  return upperShadow*lowerShadow;
}

float eyeHash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453);
}
float eyeNoise(vec2 p) {
  vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);
  return mix(mix(eyeHash(i),eyeHash(i+vec2(1,0)),f.x),
             mix(eyeHash(i+vec2(0,1)),eyeHash(i+vec2(1,1)),f.x),f.y);
}
float irisHeight(vec2 p) {
  float r=length(p)/irisRadius;
  float a=atan(p.y,p.x);
  float warp=.09*sin(a*17.0+r*14.0)+.06*sin(a*37.0-r*9.0);
  float fibers=eyeNoise(vec2((a+warp*.025)*117.0,r*2.2));
  float stroma=eyeNoise(vec2(a*61.0,r*7.0));
  float crypt=pow(max(0.0,eyeNoise(vec2(a*19.0,r*11.0))-.46)*1.85,2.0);
  float collar=exp(-pow((r-.57-.023*sin(a*23.0))/.047,2.0));
  return .00009*stroma+.000035*fibers+.00010*collar-.00020*crypt
         -irisPeripheralSag*smoothstep(irisSagStart,1.0,r);
}
float eyeSphere(vec3 o,vec3 d,vec3 c,float r) {
  vec3 q=o-c; float b=dot(q,d), h=b*b-dot(q,q)+r*r;
  if(h<0.0) return -1.0;
  float t=-b-sqrt(h);
  return t>0.000001?t:-b+sqrt(h);
}
vec3 irisLight(vec3 p,vec3 travel) {
  float radius=length(p.xy), r=radius/irisRadius;
  float edge=max(fwidth(radius),.000008);
  float opening=smoothstep(pupilRadius-edge,pupilRadius+edge,radius);
  float a=atan(p.y,p.x);
  float fiber=eyeNoise(vec2(a*160.0+sin(r*22.0),r*12.0));
  float mottled=eyeNoise(p.xy/irisRadius*13.0);
  float crypt=pow(max(0.0,eyeNoise(vec2(a*19.0,r*11.0))-.46)*1.85,2.0);
  float outer=1.0-.83*smoothstep(.86,1.02,r);
  vec3 pigment=irisPigment*(.70+.60*fiber+.35*mottled)*(1.0-crypt*.75);
  pigment=mix(pigment*vec3(.55,.39,.22),pigment,smoothstep(pupilRadius/irisRadius,.63,r));
  const float e=.000025;
  vec3 n=normalize(vec3(irisHeight(p.xy-vec2(e,0))-irisHeight(p.xy+vec2(e,0)),
                       irisHeight(p.xy-vec2(0,e))-irisHeight(p.xy+vec2(0,e)),2.0*e));
  float shade=.22+eyeKeyPower*max(dot(n,eyeKeyDirection),0.0)*.62*eyeLidVisibility(p);
  vec3 iris= pigment*outer*shade;
  iris*=1.0-smoothstep(1.0,1.12,r)*.94;
  return mix(vec3(.0007,.00035,.0002),iris,opening);
}
vec3 renderEye(vec3 viewPosition) {
  vec3 entry=(eyeFromView*vec4(viewPosition,1.0)).xyz;
  vec3 incoming=normalize(mat3(eyeFromView)*(isOrthographic?vec3(0,0,-1):normalize(viewPosition)));
  vec3 frontNormal=normalize(entry-corneaFrontCenter);
  if(abs(length(entry-corneaFrontCenter)-corneaFrontRadius)>.000025 || entry.z<corneaFrontCenter.z || dot(incoming,frontNormal)>=0.0)
    return vec3(.012,.006,.003);
  vec3 glassRay=refract(incoming,frontNormal,1.0/corneaIndex);
  float t=eyeSphere(entry+glassRay*.000001,glassRay,corneaBackCenter,corneaBackRadius);
  if(t<0.0) return vec3(.012,.006,.003);
  vec3 back=entry+glassRay*(t+.000001);
  if(back.z<corneaBackCenter.z || length(back.xy)>irisRadius+.000025) return vec3(.012,.006,.003);
  vec3 waterRay=refract(glassRay,normalize(back-corneaBackCenter),corneaIndex/aqueousIndex);
  if(waterRay.z>-.001) return vec3(.006);
  float distanceToLayer=(irisPlaneZ+.00040-back.z)/waterRay.z;
  vec3 p=back+waterRay*max(0.0,distanceToLayer);
  vec3 prev=p;
  float stride=(.00080+irisPeripheralSag)/(64.0*-waterRay.z);
  bool hit=false;
  if(p.z<irisPlaneZ+irisHeight(p.xy)) return vec3(.006,.003,.002);
  for(int j=0;j<64;j++) {
    prev=p; p+=waterRay*stride;
    if(p.z<=irisPlaneZ+irisHeight(p.xy)) {hit=true;break;}
  }
  if(!hit) return vec3(.006,.003,.002);
  for(int j=0;j<5;j++) {
    vec3 mid=(prev+p)*.5;
    if(mid.z>irisPlaneZ+irisHeight(mid.xy)) prev=mid; else p=mid;
  }
  float fresnel=.025+ .975*pow(1.0-max(0.0,dot(-incoming,frontNormal)),5.0);
  return irisLight(p,waterRay)*(1.0-fresnel);
}
`

export function bindEyeOptics(group, metadata) {
  const eyes=[]
  if (!metadata.geometryEyes) return null
  for (const side of ['Left','Right']) {
    const spec=metadata.geometryEyes[side]
    if (!spec) continue
    const mesh=group.getObjectByName(spec.meshNames.cornea)
    if (!mesh?.isSkinnedMesh) continue
    const head=mesh.skeleton.bones.findIndex(bone=>bone.name.endsWith('Head'))
    if(head<0) continue
    const original=mesh.material
    const material=new THREE.MeshPhysicalMaterial({color:0x000000,roughness:.065,metalness:0,ior:spec.corneaIor,specularIntensity:.65})
    material.name='Two-interface cornea '+side
    const uniforms={
      eyeFromView:{value:new THREE.Matrix4()},
      corneaFrontCenter:{value:new THREE.Vector3().fromArray(spec.corneaFrontCenter)},
      corneaBackCenter:{value:new THREE.Vector3().fromArray(spec.corneaBackCenter)},
      corneaBackRadius:{value:spec.corneaBackRadius},
      corneaFrontRadius:{value:spec.corneaFrontRadius},
      irisPlaneZ:{value:spec.irisPlaneZ}, irisRadius:{value:spec.irisRadius},
      pupilRadius:{value:spec.pupilRadius}, corneaIndex:{value:spec.corneaIor},aqueousIndex:{value:spec.aqueousIor},
      irisPigment:{value:new THREE.Color('#423026')}, eyeKeyDirection:{value:new THREE.Vector3(-.4,.35,.85).normalize()},eyeKeyPower:{value:2.5},
      irisPeripheralSag:{value:spec.irisPeripheralSag??.0009},irisSagStart:{value:spec.irisSagStartFraction??.76},
      eyeUpperLid:{value:(spec.upperLidProfile||Array.from({length:21},(_,i)=>[(i-10)*.0015,.004])).map(p=>new THREE.Vector2(...p)).sort((a,b)=>a.x-b.x)},
      eyeLowerLid:{value:(spec.lowerLidProfile||Array.from({length:21},(_,i)=>[(i-10)*.0015,-.004])).map(p=>new THREE.Vector2(...p)).sort((a,b)=>a.x-b.x)},
      eyeToHead:{value:new THREE.Matrix3()},eyeHeadLight:{value:new THREE.Vector3()},eyeLidZ:{value:spec.corneaFrontApexZ+.0002},eyeBlink:{value:0},
    }
    material.onBeforeCompile=shader=>{
      Object.assign(shader.uniforms,uniforms)
      shader.fragmentShader=shader.fragmentShader.replace('void main() {',optics+'\nvoid main() {')
        .replace('#include <opaque_fragment>','outgoingLight = renderEye(-vViewPosition) + totalSpecular;\n#include <opaque_fragment>')
    }
    material.customProgramCacheKey=()=> 'dh-two-interface-eye-v1'
    const parts=['sclera','iris','pupil','cornea'].map(part=>group.getObjectByName(spec.meshNames[part])).filter(Boolean).map(part=>{
      const position=part.geometry.attributes.position,normal=part.geometry.attributes.normal
      const pupilIndex=part.morphTargetDictionary?.['pupilDilate'+side]
      position.setUsage(THREE.DynamicDrawUsage);normal.setUsage(THREE.DynamicDrawUsage)
      return {mesh:part,position,normal,base:position.array.slice(),baseNormal:normal.array.slice(),
        pupilDelta:pupilIndex===undefined?null:part.geometry.morphAttributes.position[pupilIndex]?.array,
        eyeIndices:Object.entries(part.morphTargetDictionary||{}).filter(([name])=>name.startsWith('eyeLook')||name.startsWith('pupilDilate')).map(([,index])=>index)}
    })
    const entry={side,spec,mesh,parts,head,original,material,uniforms,enabled:true,pupil:0,gazeX:0,gazeY:0,
      view:new THREE.Matrix4(),local:new THREE.Matrix4(),headInverse:new THREE.Matrix4(),translation:new THREE.Matrix4().makeTranslation(...spec.center),
      rotation:new THREE.Matrix4(),direction:new THREE.Vector3(-.6,.45,.9).normalize(),euler:new THREE.Euler()}
    const priorRender=mesh.onBeforeRender
    mesh.onBeforeRender=function(renderer,scene,camera,geometry,activeMaterial,renderGroup){
      priorRender.call(this,renderer,scene,camera,geometry,activeMaterial,renderGroup)
      entry.local.copy(mesh.matrixWorld).multiply(mesh.bindMatrixInverse)
        .multiply(mesh.skeleton.bones[head].matrixWorld).multiply(mesh.skeleton.boneInverses[head]).multiply(mesh.bindMatrix)
        .multiply(entry.translation)
      entry.view.copy(camera.matrixWorldInverse).multiply(entry.local).multiply(entry.rotation)
      uniforms.eyeFromView.value.copy(entry.view).invert()
      uniforms.eyeKeyDirection.value.copy(entry.direction).transformDirection(camera.matrixWorldInverse).transformDirection(uniforms.eyeFromView.value)
      uniforms.eyeToHead.value.setFromMatrix4(entry.rotation)
      uniforms.eyeHeadLight.value.copy(entry.direction).transformDirection(entry.headInverse.copy(entry.local).invert())
      uniforms.pupilRadius.value=spec.pupilRadius+entry.pupil*spec.pupilRadiusDelta
    }
    mesh.material=material; eyes.push(entry)
  }
  return {eyes,enabled:true}
}

export function updateEyeOptics(optics, face, names, pupil=0, opts={}) {
  for(const eye of optics?.eyes||[]) {
    const side=eye.side, val=name=>face[names.indexOf(name+side)]||0
    eye.gazeY=val('eyeLookUp')-val('eyeLookDown')
    eye.gazeX=(val('eyeLookOut')-val('eyeLookIn'))*(side==='Left'?1:-1)
    const bioPupilMm=opts?.pupilMm
    const effPupil=(pupil===0&&Number.isFinite(bioPupilMm))?Math.max(-.6,Math.min(1,(bioPupilMm-3.5)/2.2)):pupil
    eye.pupil=effPupil
    const bioBlink=side==='Left'?opts?.blinkLeft:opts?.blinkRight
    eye.uniforms.eyeBlink.value=Number.isFinite(bioBlink)?Math.max(0,Math.min(1,bioBlink)):val('eyeBlink')
    const pitch=Number.isFinite(eye.rigidPitch)?eye.rigidPitch:-.29*val('eyeLookUp')+.28*val('eyeLookDown')
    const yaw=Number.isFinite(eye.rigidYaw)?eye.rigidYaw:(.34*val('eyeLookOut')-.33*val('eyeLookIn'))*(side==='Left'?1:-1)
    eye.rotation.makeRotationFromEuler(eye.euler.set(pitch,yaw,0,'YXZ'))
    const r=eye.rotation.elements,c=eye.spec.center
    // The globe rotates rigidly. Blending Cartesian look morphs would squash its
    // curvature and break the agreement between the mesh and refracting surfaces.
    for(const part of eye.parts){
      for(const slot of part.eyeIndices)part.mesh.morphTargetInfluences[slot]=0
      const p=part.position.array,n=part.normal.array,b=part.base,bn=part.baseNormal,d=part.pupilDelta
      for(let i=0;i<p.length;i+=3){
        const x=b[i]+(d?d[i]*effPupil:0)-c[0],y=b[i+1]+(d?d[i+1]*effPupil:0)-c[1],z=b[i+2]+(d?d[i+2]*effPupil:0)-c[2]
        p[i]=r[0]*x+r[4]*y+r[8]*z+c[0];p[i+1]=r[1]*x+r[5]*y+r[9]*z+c[1];p[i+2]=r[2]*x+r[6]*y+r[10]*z+c[2]
        n[i]=r[0]*bn[i]+r[4]*bn[i+1]+r[8]*bn[i+2];n[i+1]=r[1]*bn[i]+r[5]*bn[i+1]+r[9]*bn[i+2];n[i+2]=r[2]*bn[i]+r[6]*bn[i+1]+r[10]*bn[i+2]
      }
      part.position.needsUpdate=true;part.normal.needsUpdate=true
    }
  }
}

export function setEyeOptics(optics, enabled) {
  if(!optics) return
  optics.enabled=enabled
  for(const eye of optics.eyes) eye.mesh.material=enabled?eye.material:eye.original
}

export function lightEyeOptics(optics,direction,power) {
  for(const eye of optics?.eyes||[]) {
    eye.direction.copy(direction).normalize()
    eye.uniforms.eyeKeyPower.value=power
  }
}
