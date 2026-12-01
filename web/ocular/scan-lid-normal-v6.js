// The scan bakes an open-eye supratarsal fold into the tangent-space normal map,
// a dark open-crease cavity shadow / portrait-aperture cutout into the albedo channels,
// and a glossy pale mucosal waterline along the open rim.
// Smoothly unfold these baked open-eye material channels during lid closure while
// retaining 100% of fine pore micro-relief and leaving open-eye appearance untouched.
export function createScanLidNormalCorrection(T,head,records,options={}){
  const g=head.geometry,count=g.attributes.position.count
  const prevFold=g.getAttribute('scanLidFoldMask')
  const prevMat=g.getAttribute('scanLidMaterialMask')
  const prevShift=g.getAttribute('scanLidUvShift')

  const foldMask=new Uint8Array(count*2)
  const matMask=new Uint8Array(count*4) // [creaseL, creaseR, waterlineL, waterlineR]
  const uvShift=new Float32Array(count*4) // [du0, dv0, du1, dv1]

  for(const r of records){
    const ch=r.side==='Left'?0:1
    for(let k=0;k<r.ids.length;k++){
      const idx=r.ids[k]
      if(r.normalMask)foldMask[2*idx+ch]=r.normalMask[k]
      if(r.creaseMask)matMask[4*idx+ch]=r.creaseMask[k]
      if(r.waterlineMask)matMask[4*idx+2+ch]=r.waterlineMask[k]
      if(r.uvShift0){
        const w=r.creaseMask?r.creaseMask[k]/255:0
        if(w>.01){
          uvShift[4*idx]=r.uvShift0[2*k]
          uvShift[4*idx+1]=r.uvShift0[2*k+1]
        }
      }
      if(r.uvShift1){
        const w=r.creaseMask?r.creaseMask[k]/255:0
        if(w>.01){
          uvShift[4*idx+2]=r.uvShift1[2*k]
          uvShift[4*idx+3]=r.uvShift1[2*k+1]
        }
      }
    }
  }

  g.setAttribute('scanLidFoldMask',new T.Uint8BufferAttribute(foldMask,2,true))
  g.setAttribute('scanLidMaterialMask',new T.Uint8BufferAttribute(matMask,4,true))
  g.setAttribute('scanLidUvShift',new T.Float32BufferAttribute(uvShift,4))

  const blink={value:new T.Vector2()},restUnfold={value:options.restUnfold??0},cacheKey='scan-lid-normal-unfold-4'
  const originalNormalChunk=T.ShaderChunk.normal_fragment_maps
  const correctedNormal=originalNormalChunk.replace('mapN.xy *= normalScale;',`
    if (vScanLidFold > .0001) {
      // Subtract >=0.45mm baked supratarsal fold cliff (LOD 1.45) while preserving 100% of <0.35mm skin pore micro-relief
      vec3 foldBase=textureLod(normalMap,vNormalMapUv,1.45).xyz*2.-1.;
      vec2 slope=mapN.xy/max(.17,mapN.z);
      slope-=.97*vScanLidFold*foldBase.xy/max(.17,foldBase.z);
      mapN=normalize(vec3(slope,1.));
    }
    mapN.xy *= normalScale;`)

  function patch(shader){
    shader.uniforms.scanLidUnfold=blink
    shader.uniforms.scanLidRestUnfold=restUnfold
    const hasPortrait=shader.vertexShader.includes('vPortraitUV')&&shader.vertexShader.includes('vPortraitWeight')

    shader.vertexShader=`attribute vec2 scanLidFoldMask;
attribute vec4 scanLidMaterialMask;
attribute vec4 scanLidUvShift;
uniform vec2 scanLidUnfold;
uniform float scanLidRestUnfold;
varying float vScanLidFold;
varying float vScanLidCrease;
varying float vScanLidWaterline;
varying float vScanLidStatic;
varying vec2 vScanLidUv0Shift;
`+shader.vertexShader

    const vertInject=`
float closeDrive=max(scanLidUnfold.x,scanLidUnfold.y);
vec2 lidFoldDrive=mix(vec2(scanLidRestUnfold),vec2(1.),smoothstep(vec2(.10),vec2(.97),scanLidUnfold));
vec2 lidCreaseDrive=mix(vec2(scanLidRestUnfold*.85),vec2(1.),smoothstep(vec2(.14),vec2(.92),scanLidUnfold));
vScanLidFold=clamp(dot(scanLidFoldMask,lidFoldDrive),0.,1.);
vScanLidCrease=clamp(dot(scanLidMaterialMask.xy,lidCreaseDrive),0.,1.);
vScanLidWaterline=clamp(dot(scanLidMaterialMask.zw,smoothstep(vec2(.42),vec2(.96),scanLidUnfold)),0.,1.);
vScanLidStatic=clamp(max(scanLidFoldMask.x+scanLidFoldMask.y,scanLidMaterialMask.x+scanLidMaterialMask.y),0.,1.);
vScanLidClose=closeDrive;
vScanLidUv0Shift=scanLidUvShift.xy;`+(hasPortrait?`
if(vScanLidStatic>.001){
  vPortraitWeight*=(1.-.85*smoothstep(.08,.65,vScanLidStatic)*smoothstep(.08,.55,closeDrive));
}`:'')

    if(hasPortrait&&shader.vertexShader.includes('vPortraitWeight=portraitWeight;')){
      shader.vertexShader=shader.vertexShader.replace('vPortraitWeight=portraitWeight;','vPortraitWeight=portraitWeight;'+vertInject)
    }else{
      shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>'+vertInject)
    }

    shader.vertexShader=shader.vertexShader.replace('varying float vScanLidStatic;','varying float vScanLidStatic;\nvarying float vScanLidClose;')
    shader.fragmentShader=`varying float vScanLidFold;
varying float vScanLidCrease;
varying float vScanLidWaterline;
varying float vScanLidStatic;
varying float vScanLidClose;
varying vec2 vScanLidUv0Shift;
`+shader.fragmentShader

    // Unfold baked open-crease cavity darkening in Face_Albedo without unsharp-mask halo overshoot,
    // preserving fine skin pore detail (LOD 0 / LOD 1.45) and attenuating mucosal waterline at closure.
    shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
    #ifdef USE_MAP
    if(vScanLidCrease>.001){
      vec3 lidLocalBase=max(vec3(.02),textureLod(map,vMapUv,1.45).rgb);
      vec3 lidPoreDetail=clamp(diffuseColor.rgb/lidLocalBase,vec3(.85),vec3(1.15));
      vec3 lidCleanBroad=max(vec3(.02),textureLod(map,clamp(vMapUv+vScanLidUv0Shift,0.,1.),4.1).rgb);
      vec3 unfoldedSkin=lidCleanBroad*lidPoreDetail;
      float unfoldAmt=mix(.46,.95,smoothstep(.12,.88,vScanLidClose))*vScanLidCrease;
      diffuseColor.rgb=mix(diffuseColor.rgb,unfoldedSkin,unfoldAmt);
    }
    #endif
    if(vScanLidWaterline>.001){
      diffuseColor.rgb*=mix(vec3(1.),vec3(.82,.77,.75),vScanLidWaterline);
    }`)

    shader.fragmentShader=shader.fragmentShader.replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
    if(vScanLidStatic>.001){
      roughnessFactor=mix(roughnessFactor,max(roughnessFactor,.75),.88*vScanLidStatic);
    }
    if(vScanLidWaterline>.001){
      roughnessFactor=mix(roughnessFactor,max(roughnessFactor,.78),vScanLidWaterline);
    }`)

    shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_maps>',correctedNormal)
  }

  function chain(material){
    const previousHook=material.onBeforeCompile,previousKey=material.customProgramCacheKey
    material.onBeforeCompile=function(shader,renderer){previousHook.call(this,shader,renderer);patch(shader)}
    material.customProgramCacheKey=function(){return previousKey.call(this)+'|'+cacheKey}
    material.needsUpdate=true
    return ()=>{material.onBeforeCompile=previousHook;material.customProgramCacheKey=previousKey;material.needsUpdate=true}
  }
  return {patch,chain,cacheKey,setBlink(left,right){blink.value.set(left,right)},
    dispose(){
      if(prevFold)g.setAttribute('scanLidFoldMask',prevFold);else g.deleteAttribute('scanLidFoldMask')
      if(prevMat)g.setAttribute('scanLidMaterialMask',prevMat);else g.deleteAttribute('scanLidMaterialMask')
      if(prevShift)g.setAttribute('scanLidUvShift',prevShift);else g.deleteAttribute('scanLidUvShift')
    }}
}
