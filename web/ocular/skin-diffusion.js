import * as T from 'three'
import {FullScreenQuad} from 'three/addons/postprocessing/Pass.js'

/** Screen-space, depth-aware diffusion of skin diffuse radiance only.
 * Specular, lashes, tear film and eyeballs stay in the original sharp image.
 * This finite screen-space approximation does not reconstruct hidden transport. */
export function createSkinDiffusion(renderer,scene){
  const options={type:T.HalfFloatType,minFilter:T.LinearFilter,magFilter:T.LinearFilter,depthBuffer:false}
  const source=new T.WebGLRenderTarget(1,1,{...options,depthBuffer:true})
  source.depthTexture=new T.DepthTexture(1,1,T.UnsignedIntType)
  source.samples=4
  const horizontal=new T.WebGLRenderTarget(1,1,options),vertical=new T.WebGLRenderTarget(1,1,options)
  const occluder=new T.ShaderMaterial({side:T.DoubleSide,toneMapped:false,
    vertexShader:'void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader:'void main(){gl_FragColor=vec4(0.);}'})
  const vertex='varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}'
  const blur=new T.ShaderMaterial({depthTest:false,depthWrite:false,toneMapped:false,uniforms:{
    inputMap:{value:null},maskMap:{value:source.texture},depthMap:{value:source.depthTexture},
    axis:{value:new T.Vector2(1,0)},size:{value:new T.Vector2(1,1)},focalPixels:{value:1},nearFar:{value:new T.Vector2(1,1800)}
  },vertexShader:vertex,fragmentShader:/* glsl */`
    #include <packing>
    varying vec2 vUv;
    uniform sampler2D inputMap,maskMap,depthMap;
    uniform vec2 axis,size,nearFar;
    uniform float focalPixels;
    float viewDepth(vec2 uv){return -perspectiveDepthToViewZ(textureLod(depthMap,uv,0.).r,nearFar.x,nearFar.y);}
    void main(){
      float centerCoverage=textureLod(maskMap,vUv,0.).a;
      if(centerCoverage<.001){gl_FragColor=vec4(0.);return;}
      float z=viewDepth(vUv);
      // Sample spacing is 0.4 mm in the image plane at this skin depth.
      vec2 stepUV=axis*(.4*focalPixels/max(z,1.))/size;
      vec3 sum=vec3(0.),weights=vec3(0.);
      for(int i=-4;i<=4;i++){
        float d=float(i);vec2 uv=vUv+d*stepUV;
        float coverage=textureLod(maskMap,uv,0.).a;
        float keep=coverage;
        keep*=exp(-pow((viewDepth(uv)-z)/(.85+.16*abs(d)),2.));
        // Longer red transport than green and blue; normalized separately.
        vec3 w=exp(-.5*d*d/vec3(4.84,1.,.25))*keep;
        sum+=textureLod(inputMap,uv,0.).rgb/max(coverage,.001)*w;weights+=w;
      }
      gl_FragColor=vec4(sum/max(weights,vec3(1.e-5))*centerCoverage,centerCoverage);
    }`})
  const composite=new T.ShaderMaterial({depthTest:false,depthWrite:false,uniforms:{
    beauty:{value:null},originalDiffuse:{value:source.texture},scatteredDiffuse:{value:vertical.texture},strength:{value:.62},display:{value:0}
  },vertexShader:vertex,fragmentShader:/* glsl */`
    varying vec2 vUv;
    uniform sampler2D beauty,originalDiffuse,scatteredDiffuse;
    uniform float strength,display;
    void main(){
      vec4 base=texture2D(beauty,vUv),unscattered=texture2D(originalDiffuse,vUv);
      vec3 scattered=texture2D(scatteredDiffuse,vUv).rgb;
      // Both diffuse buffers already contain MSAA coverage. Applying alpha
      // again would brighten half-covered lash/skin boundary pixels.
      vec3 result=max(vec3(0.),base.rgb+strength*(scattered-unscattered.rgb));
      gl_FragColor=vec4(result,base.a);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`})
  const blurQuad=new FullScreenQuad(blur),compositeQuad=new FullScreenQuad(composite)
  let width=1,height=1
  function resize(w,h){if(w===width&&h===height)return;width=w;height=h;for(const t of[source,horizontal,vertical])t.setSize(w,h);blur.uniforms.size.value.set(w,h)}
  function render(beauty,camera,target=null,innerScissor=null,outerScissor=null){
    const saved=[],captureUniforms=new Set(),clear=new T.Color(),background=scene.background
    const alpha=renderer.getClearAlpha(),shadows=renderer.shadowMap.autoUpdate,shadowUpdate=renderer.shadowMap.needsUpdate
    const prevAutoClear=renderer.autoClear,dpr=renderer.getPixelRatio()||1
    const applyScissor=r=>renderer.setScissor(r.x/dpr,r.y/dpr,r.width/dpr,r.height/dpr)
    renderer.getClearColor(clear)
    scene.traverse(object=>{
      if(!object.isMesh)return
      const material=object.material
      if(material?.userData?.diffusionCapture){captureUniforms.add(material.userData.diffusionCapture)}
      else{saved.push([object,material]);object.material=occluder}
    })
    try{
      captureUniforms.forEach(u=>u.value=1)
      scene.background=null;renderer.setClearColor(0,0);renderer.shadowMap.autoUpdate=false;renderer.shadowMap.needsUpdate=false
      renderer.setRenderTarget(source)
      if(outerScissor){
        renderer.autoClear=false;renderer.setScissorTest(true)
        applyScissor(outerScissor)
        renderer.clear(true,true,false)
      }
      renderer.render(scene,camera)
    }finally{
      captureUniforms.forEach(u=>u.value=0)
      for(const [object,material]of saved)object.material=material
      scene.background=background;renderer.setClearColor(clear,alpha);renderer.shadowMap.autoUpdate=shadows;renderer.shadowMap.needsUpdate=shadowUpdate
    }
    blur.uniforms.focalPixels.value=.5*height*camera.projectionMatrix.elements[5]
    blur.uniforms.nearFar.value.set(camera.near,camera.far)
    blur.uniforms.inputMap.value=source.texture;blur.uniforms.axis.value.set(1,0)
    renderer.setRenderTarget(horizontal)
    if(outerScissor){renderer.autoClear=false;renderer.setScissorTest(true);applyScissor(outerScissor)}
    blurQuad.render(renderer)
    blur.uniforms.inputMap.value=horizontal.texture;blur.uniforms.axis.value.set(0,1)
    renderer.setRenderTarget(vertical)
    if(innerScissor){renderer.setScissorTest(true);applyScissor(innerScissor)}
    blurQuad.render(renderer)
    composite.uniforms.beauty.value=beauty
    renderer.setRenderTarget(target)
    if(innerScissor){renderer.setScissorTest(true);applyScissor(innerScissor)}
    compositeQuad.render(renderer)
    if(outerScissor||innerScissor){renderer.setScissorTest(false);renderer.autoClear=prevAutoClear}
  }
  return {resize,render,source,horizontal,vertical,dispose(){for(const t of[source,horizontal,vertical])t.dispose();occluder.dispose();blur.dispose();composite.dispose();blurQuad.dispose();compositeQuad.dispose()}}
}
