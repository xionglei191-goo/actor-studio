/** Reference-conditioned pigmentation and inferred fine relief.
 * Source luminance is intentionally removed: its closed-lid shadows must not
 * remain stuck to the skin when this independent mesh opens or turns. */
export async function loadSkinField(T){
  const texture=await new T.TextureLoader().loadAsync('/assets/detail/ocular/v4/identity-closed-source.png')
  texture.colorSpace=T.SRGBColorSpace;texture.anisotropy=8
  const canvas=document.createElement('canvas');canvas.width=canvas.height=64
  const context=canvas.getContext('2d',{willReadFrequently:true});context.drawImage(texture.image,0,0,64,64)
  const pixels=context.getImageData(0,0,64,64).data,mean=new T.Vector3()
  const linear=x=>(x/=255)<=.04045?x/12.92:((x+.055)/1.055)**2.4
  for(let i=0;i<pixels.length;i+=4){mean.x+=linear(pixels[i]);mean.y+=linear(pixels[i+1]);mean.z+=linear(pixels[i+2])}
  mean.multiplyScalar(1/(pixels.length/4))
  const luminance=mean.dot(new T.Vector3(.2126,.7152,.0722))
  return {texture,chroma:mean.multiplyScalar(1/luminance)}
}

export const skinFieldShader=/* glsl */`
uniform sampler2D identitySkinField;
uniform vec3 identitySkinChroma;
uniform float identitySkinStrength;
uniform float identityReliefStrength;
varying vec3 closedSkin;
vec3 regionalCoordinates(){
  float u=(closedSkin.x+14.15)/28.15;
  // Fit of the synthesized source's lash-free seam, used only to register skin.
  float y=.562+.122*u-.107*u*u-.091*u*u*u;
  vec2 uv=vec2((244.+950.*u)/1448.,1.-y+closedSkin.z*(950./28.15)/1086.);
  float edge=smoothstep(0.,.07,uv.x)*(1.-smoothstep(.93,1.,uv.x));
  edge*=smoothstep(0.,.07,uv.y)*(1.-smoothstep(.93,1.,uv.y));
  // Exclude the dark closure seam and pink wet tissue: these have real geometry.
  float awayFromSeam=smoothstep(.30,1.05,abs(closedSkin.z));
  return vec3(clamp(uv,0.,1.),edge*awayFromSeam);
}
vec3 regionalSkin(vec3 colour){
  vec3 q=regionalCoordinates();
  vec3 sampleRGB=texture2D(identitySkinField,q.xy).rgb;
  float yRGB=dot(sampleRGB,vec3(.2126,.7152,.0722));
  vec3 chroma=sampleRGB/max(yRGB,.02)/identitySkinChroma;
  return colour*mix(vec3(1.),clamp(chroma,vec3(.55),vec3(1.5)),identitySkinStrength*q.z);
}
// Experimental high-pass relief prior. This is not recovered measured geometry:
// a single generated photograph cannot separate shading from surface height.
float regionalHeight(vec2 uv){
  float fine=dot(textureLod(identitySkinField,uv,1.5).rgb,vec3(.2126,.7152,.0722));
  float broad=dot(textureLod(identitySkinField,uv,4.).rgb,vec3(.2126,.7152,.0722));
  return .10*(log(fine+.02)-log(broad+.02));
}
vec3 regionalReliefGradient(){
  vec3 q=regionalCoordinates();
  vec2 delta=2./vec2(textureSize(identitySkinField,0));
  vec2 gradient=vec2(regionalHeight(q.xy+vec2(delta.x,0.))-regionalHeight(q.xy-vec2(delta.x,0.)),
                     regionalHeight(q.xy+vec2(0.,delta.y))-regionalHeight(q.xy-vec2(0.,delta.y)))/(2.*delta);
  float weight=q.z*identityReliefStrength;
  return vec3(dot(gradient,dFdx(q.xy)),dot(gradient,dFdy(q.xy)),1.)*weight;
}
`
