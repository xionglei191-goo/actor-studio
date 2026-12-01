import * as THREE from 'three'
import {FullScreenQuad} from 'three/addons/postprocessing/Pass.js'
import {createSkinDiffusion} from './skin-diffusion.js'

const halton=(n,b)=>{let f=1,x=0;while(n>0){f/=b;x+=f*(n%b);n=Math.floor(n/b)}return x}

/** Thin-lens image accumulation. Motion is frozen by the caller during exposure.
 * Samples are accumulated in linear HDR, and displayed with one tone-map pass. */
export function createEyeRenderer(renderer,scene,camera){
  const options={type:THREE.HalfFloatType,depthBuffer:true,minFilter:THREE.LinearFilter,magFilter:THREE.LinearFilter}
  const sample=new THREE.WebGLRenderTarget(1,1,options)
  const beauty=new THREE.WebGLRenderTarget(1,1,options),skin=createSkinDiffusion(renderer,scene)
  beauty.samples=4
  const buffers=[new THREE.WebGLRenderTarget(1,1,{...options,depthBuffer:false}),new THREE.WebGLRenderTarget(1,1,{...options,depthBuffer:false})]
  const vertex='varying vec2 vUv; void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}'
  const mixMaterial=new THREE.ShaderMaterial({depthTest:false,depthWrite:false,toneMapped:false,uniforms:{frame:{value:null},previous:{value:null},weight:{value:1}},vertexShader:vertex,fragmentShader:'uniform sampler2D frame;uniform sampler2D previous;uniform float weight;varying vec2 vUv;void main(){vec3 c=texture2D(frame,vUv).rgb;vec3 p=texture2D(previous,vUv).rgb;gl_FragColor=vec4(mix(p,c,weight),1.);}'})
  const displayMaterial=new THREE.ShaderMaterial({depthTest:false,depthWrite:false,uniforms:{image:{value:null}},vertexShader:vertex,fragmentShader:'uniform sampler2D image;varying vec2 vUv;void main(){gl_FragColor=vec4(texture2D(image,vUv).rgb,1.);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}'})
  const mixQuad=new FullScreenQuad(mixMaterial),displayQuad=new FullScreenQuad(displayMaterial)
  const lensCamera=camera.clone(),size=new THREE.Vector2()
  let count=0,previous=0,width=1,height=1,hasFullFrame=false
  const stats={fullFrames:0,partialFrames:0,lastRedrawAreaPct:100,avgRedrawAreaPct:100,totalAreaAccum:0}
  function resize(){renderer.getDrawingBufferSize(size);if(width===size.x&&height===size.y)return;width=size.x;height=size.y;sample.setSize(width,height);beauty.setSize(width,height);skin.resize(width,height);buffers.forEach(b=>b.setSize(width,height));reset()}
  function reset(){count=0;previous=0;hasFullFrame=false}
  function clampRect(rect,pad=0){
    const x0=Math.max(0,Math.floor(rect.x-pad)),y0=Math.max(0,Math.floor(rect.y-pad))
    const x1=Math.min(width,Math.ceil(rect.x+rect.width+pad)),y1=Math.min(height,Math.ceil(rect.y+rect.height+pad))
    return x1>x0&&y1>y0?{x:x0,y:y0,width:x1-x0,height:y1-y0}:null
  }
  function draw(camera,target,diffusion,scissor=null){
    const usePartial=!!(scissor&&target===null&&hasFullFrame)
    const inner=usePartial?clampRect(scissor,0):null
    const outer=inner?clampRect(inner,14):null
    const areaPct=inner?(inner.width*inner.height*100/Math.max(1,width*height)):100
    if(inner&&outer&&areaPct<68){
      const prevAuto=renderer.autoClear,dpr=renderer.getPixelRatio()||1
      renderer.autoClear=false;renderer.setScissorTest(true)
      renderer.setRenderTarget(beauty)
      renderer.setScissor(outer.x/dpr,outer.y/dpr,outer.width/dpr,outer.height/dpr)
      renderer.clear(true,true,false)
      renderer.render(scene,camera)
      if(diffusion){
        renderer.setScissorTest(false);renderer.autoClear=prevAuto
        skin.render(beauty.texture,camera,target,inner,outer)
      }else{
        displayMaterial.uniforms.image.value=beauty.texture
        renderer.setRenderTarget(target)
        renderer.setScissorTest(true)
        renderer.setScissor(inner.x/dpr,inner.y/dpr,inner.width/dpr,inner.height/dpr)
        displayQuad.render(renderer)
        renderer.setScissorTest(false);renderer.autoClear=prevAuto
      }
      stats.partialFrames++;stats.lastRedrawAreaPct=areaPct
      stats.totalAreaAccum+=areaPct;stats.avgRedrawAreaPct=stats.totalAreaAccum/(stats.fullFrames+stats.partialFrames)
      return
    }
    renderer.setRenderTarget(beauty);renderer.render(scene,camera)
    if(diffusion)skin.render(beauty.texture,camera,target)
    else{displayMaterial.uniforms.image.value=beauty.texture;renderer.setRenderTarget(target);displayQuad.render(renderer)}
    if(target===null){
      hasFullFrame=true;stats.fullFrames++;stats.lastRedrawAreaPct=100
      stats.totalAreaAccum+=100;stats.avgRedrawAreaPct=stats.totalAreaAccum/(stats.fullFrames+stats.partialFrames)
    }
  }
  function render({photo=false,aperture=.6,focusPoint=new THREE.Vector3(0,0,9),maxSamples=96,skinDiffusion=true,scissor=null}={}){
    renderer.info.autoReset=false;renderer.info.reset()
    resize()
    if(!photo){draw(camera,null,skinDiffusion,scissor);return 0}
    if(count<maxSamples){
      camera.updateMatrixWorld();lensCamera.copy(camera);lensCamera.projectionMatrix.copy(camera.projectionMatrix)
      const radius=.5*aperture*Math.sqrt(halton(count+1,2)),angle=2*Math.PI*halton(count+1,3)
      const dx=radius*Math.cos(angle),dy=radius*Math.sin(angle)
      const right=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,0),up=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,1),forward=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,2)
      const focus=Math.max(1,new THREE.Vector3().subVectors(camera.position,focusPoint).dot(forward))
      lensCamera.position.addScaledVector(right,dx).addScaledVector(up,dy)
      lensCamera.projectionMatrix.elements[8]-=camera.projectionMatrix.elements[0]*dx/focus
      lensCamera.projectionMatrix.elements[9]-=camera.projectionMatrix.elements[5]*dy/focus
      lensCamera.projectionMatrix.elements[8]+=(halton(count+1,5)-.5)*2/width
      lensCamera.projectionMatrix.elements[9]+=(halton(count+1,7)-.5)*2/height
      lensCamera.projectionMatrixInverse.copy(lensCamera.projectionMatrix).invert();lensCamera.updateMatrixWorld()
      draw(lensCamera,sample,skinDiffusion)
      const next=1-previous
      mixMaterial.uniforms.frame.value=sample.texture;mixMaterial.uniforms.previous.value=buffers[previous].texture;mixMaterial.uniforms.weight.value=1/(count+1)
      renderer.setRenderTarget(buffers[next]);mixQuad.render(renderer);previous=next;count++
    }
    displayMaterial.uniforms.image.value=buffers[previous].texture;renderer.setRenderTarget(null);displayQuad.render(renderer)
    return count
  }
  return {render,reset,getSamples:()=>count,getStats:()=>({...stats}),resetStats(){stats.fullFrames=0;stats.partialFrames=0;stats.lastRedrawAreaPct=100;stats.avgRedrawAreaPct=100;stats.totalAreaAccum=0},skinDiffusion:skin,dispose(){sample.dispose();beauty.dispose();skin.dispose();buffers.forEach(b=>b.dispose());mixMaterial.dispose();displayMaterial.dispose();mixQuad.dispose();displayQuad.dispose()}}
}
