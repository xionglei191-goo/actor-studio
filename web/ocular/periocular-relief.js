export async function loadPeriocularRelief(T){
 const base='/assets/detail/ocular/v4/lps-periocular/'
 const metadata=await fetch(base+'source.json').then(r=>{if(!r.ok)throw Error('Missing periocular scan metadata');return r.json()})
 const bytes=await fetch(base+metadata.file).then(r=>{if(!r.ok)throw Error('Missing periocular scan differential field');return r.arrayBuffer()})
 if(bytes.byteLength!==metadata.width*metadata.height*16)throw Error('Invalid periocular scan field size')
 const texture=new T.DataTexture(new Float32Array(bytes),metadata.width,metadata.height,T.RGBAFormat,T.FloatType)
 texture.minFilter=texture.magFilter=T.LinearFilter;texture.flipY=false;texture.colorSpace=T.NoColorSpace;texture.needsUpdate=true
 return {texture,metadata,bounds:new T.Vector4().fromArray(metadata.sourceUV),size:new T.Vector2(metadata.width,metadata.height)}
}
export const periocularReliefShader=/* glsl */`
uniform sampler2D periocularRelief;
uniform vec4 periocularSourceBounds;
uniform vec2 periocularSourceSize;
uniform float periocularReliefStrength;
vec3 periocularGradient(vec3 rest){
 float u=(rest.x+14.15)/28.15;
 float arch=pow(max(0.,sin(3.14159265*clamp(u,0.,1.))),.70);
 float top=step(0.,rest.z);
 float rim=1218.-6.*u+mix(49.,-52.,top)*arch;
 vec2 source=vec2(2222.+244.*u,rim-rest.z*(244./28.15))/4096.;
 vec2 uv=(source-periocularSourceBounds.xy)/(periocularSourceBounds.zw-periocularSourceBounds.xy);
 vec3 g=texture2D(periocularRelief,clamp(uv,0.,1.)).rgb;
 float edge=smoothstep(0.,.03,uv.x)*(1.-smoothstep(.97,1.,uv.x))*smoothstep(0.,.03,uv.y)*(1.-smoothstep(.97,1.,uv.y));
 // Gain is an artistic millimetre-per-normalized-height scale, not measurement.
 vec2 gradient=g.xy*periocularSourceSize*3.;
 float weight=g.z*edge*periocularReliefStrength;
 return vec3(vec2(dot(gradient,dFdx(uv)),dot(gradient,dFdy(uv)))*weight,min(1.,weight));
}
`
