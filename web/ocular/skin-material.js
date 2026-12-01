import {skinFieldShader} from './skin-field.js'
import {periocularReliefShader} from './periocular-relief.js'
/** Periocular skin with separate pigmentation, relief and reflection.
 * Diffuse radiance is also exposed to a depth-aware spatial diffusion pass.
 * Neither material data nor transport is a measured BSSRDF of the identity. */
export function createEyelidMaterial(T,micro,browTexture,skinMaps){
  const key={value:new T.Vector3(-35,35,58)},pose={value:new T.Vector2(0,0)},capture={value:0}
  const mat=new T.MeshPhysicalMaterial({map:micro.map,normalMap:micro.normal,roughnessMap:micro.roughness,
    normalScale:new T.Vector2(.72,.72),vertexColors:true,roughness:.59,metalness:0,ior:1.4,
    specularIntensity:.68,clearcoat:.035,clearcoatRoughness:.32})
  mat.name='Periocular skin with separated diffuse transport'
  mat.userData.eyelidMaterialVersion=4
  mat.userData.diffusionCapture=capture
  const controls={pigment:{value:skinMaps?.pigment ? .28 : 0},scan:{value:skinMaps?.relief ? 1 : 0},regional:{value:skinMaps?.identityField ? .45 : 0},regionalRelief:{value:skinMaps?.identityField ? .7 : 0},periocular:{value:skinMaps?.periocular ? 1 : 0}}
  const scanBoxes=(skinMaps?.reliefBoxes??[
    [.5546875,.65234375,.5908203125,.669921875],
    [.3564453125,.66796875,.38671875,.6923828125]
  ]).map(box=>box.isVector4?box:new T.Vector4().fromArray(box))
  mat.userData.skinControls=controls
  mat.customProgramCacheKey=()=> 'eyelid-skin-v4-regional-'+Boolean(skinMaps)
  const functions=/* glsl */`
uniform vec2 eyelidPose;
uniform sampler2D browPigment;
uniform float skinCapture;
uniform sampler2D skinPigment;
uniform vec3 skinPigmentMean;
uniform float skinPigmentStrength;
uniform sampler2D skinScan;
uniform float skinScanStrength;
uniform vec4 skinReliefBoxes[2];
varying vec3 skinRest;
varying float skinMetric;
float skinHash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float skinNoise(vec2 p){
  vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
  return mix(mix(skinHash(i),skinHash(i+vec2(1.,0.)),f.x),mix(skinHash(i+vec2(0.,1.)),skinHash(i+vec2(1.)),f.x),f.y);
}
float skinCloud(vec2 p){return .57*skinNoise(p)+.28*skinNoise(p*2.07+4.7)+.15*skinNoise(p*4.31-2.1);}
float scanPatch(vec2 p,vec4 box){
  // Mirrored sampling has continuous value at tile edges. Two unrelated
  // measured patches and different periods reduce a visible repeating stamp.
  vec2 q=1.-abs(mod(p,2.)-1.);
  vec2 uv=mix(box.xy,box.zw,.025+.95*q);
  float detailed=textureLod(skinScan,uv,0.).r;
  float broad=textureLod(skinScan,uv,3.1).r;
  return detailed-broad;
}
float scannedRelief(vec3 rest){
  vec2 p=rest.xy;
  float a=scanPatch(p/vec2(7.8,3.8)+vec2(.13,.29),skinReliefBoxes[0]);
  float b=scanPatch(mat2(.83,-.56,.56,.83)*p/vec2(6.5,5.3)+vec2(.67,.17),skinReliefBoxes[1]);
  float blend=smoothstep(.15,.85,skinNoise(p*.16));
  float thin=exp(-pow(abs(rest.z)/5.6,2.));
  return clamp(mix(a,b,blend)*.85,-.035,.035)*mix(1.,.58,thin)*skinScanStrength;
}
// Overlapping, stretched bands of relief; neither a painted stroke nor an
// outlined level set. Peaks and furrows have soft flanks under raking light.
float tissueReliefBand(vec2 p,vec2 seed){
  vec2 lattice=mat2(.80,-.60,.60,.80)*p+seed;
  float field=.71*skinNoise(lattice)+.29*skinNoise(mat2(.42,.91,-.91,.42)*p*1.79-seed);
  float surface=smoothstep(.18,.80,field);
  return .58*(surface-.5)-.29*(1.-surface)*(1.-surface);
}
vec2 lidMesostructure(vec3 rest){
  float x=rest.x,d=abs(rest.z),upper=step(0.,rest.z);
  float temporal=smoothstep(4.,15.,x);
  float skin=smoothstep(-19.,-13.8,x)*(1.-smoothstep(15.,21.,x));
  skin*=smoothstep(.08,.47,d)*(1.-smoothstep(6.2,12.2,d));
  float density=skinNoise(vec2(x*.26+3.,d*.48+upper*13.));
  float drift=.18*sin(x*.48+1.3*upper)+.17*(skinNoise(vec2(x*.72,d*.29))-.5);
  float slope=mix(-.105,.040,upper)+.13*temporal;
  vec2 flow=vec2(x,d+drift+x*slope);
  vec2 mainScale=vec2(.94,mix(.43,.28,upper));
  float fine=tissueReliefBand(flow/mainScale,vec2(8.9+upper*7.,4.1));
  vec2 crossFlow=vec2(x+.32*d,d-.34*x+.13*sin(.6*x));
  float secondary=tissueReliefBand(crossFlow/vec2(.71,.45),vec2(49.3,15.7+upper));
  float depth=mix(.032,.041,upper)*(1.-.25*eyelidPose.x*upper);
  float strength=smoothstep(.22,.68,density);
  float relief=skin*depth*((.39+.61*strength)*fine+
    (.23+.12*temporal+.12*(1.-upper))*(1.-.52*strength)*secondary);
  return vec2(relief,skin);
}
`
  mat.onBeforeCompile=shader=>{
    shader.uniforms.eyelidPose=pose;shader.uniforms.browPigment={value:browTexture}
    shader.uniforms.skinCapture=capture
    shader.uniforms.skinPigment={value:skinMaps?.pigment??micro.map}
    shader.uniforms.skinPigmentMean={value:skinMaps?.pigmentMean??new T.Vector3(1,1,1)}
    shader.uniforms.skinPigmentStrength=controls.pigment
    shader.uniforms.skinScan={value:skinMaps?.relief??micro.map}
    shader.uniforms.skinScanStrength=controls.scan
    shader.uniforms.skinReliefBoxes={value:scanBoxes}
    shader.uniforms.identitySkinField={value:skinMaps?.identityField?.texture??micro.map}
    shader.uniforms.identitySkinChroma={value:skinMaps?.identityField?.chroma??new T.Vector3(1,1,1)}
    shader.uniforms.identitySkinStrength=controls.regional
    shader.uniforms.identityReliefStrength=controls.regionalRelief
    shader.uniforms.periocularRelief={value:skinMaps?.periocular?.texture??micro.map}
    shader.uniforms.periocularSourceBounds={value:skinMaps?.periocular?.bounds??new T.Vector4(0,0,1,1)}
    shader.uniforms.periocularSourceSize={value:skinMaps?.periocular?.size??new T.Vector2(1,1)}
    shader.uniforms.periocularReliefStrength=controls.periocular
    shader.vertexShader='attribute vec3 skinBind; attribute vec3 skinClosed; varying vec3 closedSkin; varying vec3 skinRest; varying float skinMetric;\n'+shader.vertexShader
    shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>\nskinRest=skinBind;closedSkin=skinClosed;skinMetric=length(modelMatrix[0].xyz);')
    shader.fragmentShader=skinFieldShader+'\n'+periocularReliefShader+'\n'+functions+'\n'+shader.fragmentShader
    shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',/* glsl */`
      vec4 skinBeforeMap=diffuseColor;
      #include <map_fragment>
      float thinMap=exp(-pow(abs(skinRest.z)/5.8,2.));
      diffuseColor=mix(skinBeforeMap,diffuseColor,1.-.74*thinMap);
    `)
    shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',/* glsl */`#include <color_fragment>
      vec2 buv=(skinRest.xy+vec2(14.6,-7.2))/vec2(37.6,12.);
      if(all(greaterThan(buv,vec2(0.)))&&all(lessThan(buv,vec2(1.)))){
        float hairs=texture2D(browPigment,buv).r;
        diffuseColor.rgb*=1.-vec3(.85,.84,.83)*hairs;
      }
      float ld=abs(skinRest.z),thinLid=exp(-pow(ld/5.6,2.));
      float capillary=(skinCloud(skinRest.xy*.67)-.5)*.075+(skinNoise(skinRest.xy*3.1)-.5)*.018;
      // Vascular colour and scattered pigment vary at independent spatial scales.
      // The small blue shift removes the old uniformly orange periocular tint.
      diffuseColor.rgb*=vec3(.96,1.005,1.065)*
        vec3(1.+capillary*(.50+.30*thinLid),1.-capillary*.34,1.-capillary*.21);
      float pigment=skinCloud(skinRest.xy*.22+5.1)-.5;
      diffuseColor.rgb*=1.+pigment*.055;
      // Colour detail is normalized and sampled in material coordinates. It
      // never replaces the fitted person's colour or carries an eye photograph.
      vec2 pigmentUV=skinRest.xy/24.+vec2(.173,.297);
      vec3 pigmentRatio=texture2D(skinPigment,pigmentUV).rgb/skinPigmentMean;
      diffuseColor.rgb*=mix(vec3(1.),clamp(pigmentRatio,vec3(.55),vec3(1.65)),skinPigmentStrength);
      diffuseColor.rgb=regionalSkin(diffuseColor.rgb);
    `)
    shader.fragmentShader=shader.fragmentShader.replace('#include <roughnessmap_fragment>',/* glsl */`#include <roughnessmap_fragment>
      vec2 meso=lidMesostructure(skinRest);
      float ldRough=abs(skinRest.z);
      float lidField=exp(-pow(ldRough/5.8,2.));
      float oilBreakup=skinCloud(skinRest.xy*vec2(.59,1.12)+vec2(9.2,3.7));
      float rimOil=exp(-pow(ldRough/1.45,2.));
      float mobileOil=exp(-pow((ldRough-2.3)/2.55,2.));
      float oil=(.103*rimOil+.050*mobileOil)*mix(.48,1.30,oilBreakup);
      float dry=skinCloud(skinRest.xy*vec2(1.8,2.5))-.5;
      roughnessFactor=mix(roughnessFactor,.53,.80*lidField)+.078*dry+.032*(1.-lidField)-oil;
      roughnessFactor=clamp(roughnessFactor,.36,.70);
    `)
    shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_begin>',
      '#include <normal_fragment_begin>\nvec3 skinMacroNormal=normal;')
    shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_maps>',/* glsl */`#include <normal_fragment_maps>
      float poreDistance=abs(skinRest.z),poreLid=exp(-pow(poreDistance/5.8,2.));
      float poreAmplitude=mix(.86,.29,poreLid)*(1.-.20*eyelidPose.x*step(0.,skinRest.z)*poreLid);
      normal=normalize(mix(skinMacroNormal,normal,poreAmplitude));
      vec3 regionalGradient=regionalReliefGradient();
      vec3 scanGradient=periocularGradient(skinRest);
      regionalGradient*=1.-.55*scanGradient.z;
      vec2 skinHeight=vec2(meso.x,scannedRelief(skinRest))*skinMetric;
      vec3 sigmaX=dFdx(-vViewPosition),sigmaY=dFdy(-vViewPosition);
      vec3 r1=cross(sigmaY,normal),r2=cross(normal,sigmaX);
      float det=dot(sigmaX,r1);
      // Wider skin relief remains resolved after the fine scan detail is gone.
      float footprint=max(length(dFdx(skinRest.xz)),length(dFdy(skinRest.xz)));
      vec2 resolved=1.-smoothstep(vec2(.055,.035),vec2(.20,.13),vec2(footprint));
      // Blend differential fields after differentiation: the transition mask
      // must not turn a constant source-height offset into a spurious crease.
      resolved*=vec2(1.-.85*max(regionalGradient.z,scanGradient.z),1.-scanGradient.z);
      vec3 gradient=sign(det)*(dot(dFdx(skinHeight),resolved)*r1+dot(dFdy(skinHeight),resolved)*r2);
      gradient+=sign(det)*skinMetric*(regionalGradient.x*r1+regionalGradient.y*r2)*(1.-smoothstep(.035,.13,footprint));
      gradient+=sign(det)*skinMetric*(scanGradient.x*r1+scanGradient.y*r2)*(1.-smoothstep(.055,.20,footprint));
      if(abs(det)>1.e-12)normal=normalize(abs(det)*normal-gradient);
    `)
    // Keep direct-light visibility, intensity and PBR specular. Only diffuse
    // irradiance uses a broader, wavelength-dependent angular response.
    let lighting=T.ShaderChunk.lights_physical_pars_fragment
    const original='reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );'
    if(!lighting.includes(original))throw Error('Unsupported Three.js physical lighting chunk for eyelid skin')
    lighting=lighting.replace(original,/* glsl */`
      float lidThin=exp(-pow(abs(skinRest.z)/6.0,2.));
      float macroNL=dot(normalize(vNormal),directLight.direction);
      vec3 width=vec3(.32,.14,.07);
      vec3 diffusion=max(vec3(0.),(vec3(macroNL)+width)/((vec3(1.)+width)*(vec3(1.)+width)));
      vec3 transport=mix(vec3(dotNL),diffusion,.10+.10*lidThin);
      reflectedLight.directDiffuse += transport*directLight.color*BRDF_Lambert(material.diffuseColor);
    `)
    shader.fragmentShader=shader.fragmentShader.replace('#include <lights_physical_pars_fragment>',lighting)
    shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',/* glsl */`
      if(skinCapture>.5){outgoingLight=reflectedLight.directDiffuse+reflectedLight.indirectDiffuse;diffuseColor.a=1.;}
      #include <opaque_fragment>
    `)
  }
  return {mat,key,setPose({blink=0,gazePitch=0}={}){pose.value.set(blink,gazePitch)}}
}
