export const opticalVertex = /* glsl */`
varying vec3 eyePoint;
void main(){eyePoint=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}
`

export const opticalFragment = /* glsl */`
varying vec3 eyePoint;
uniform float uApex,uBackApex,uIrisZ,uPupil,uMelanin,uAmber,uClosure,uAmbient,uOrthographic,uLidDepth;
uniform float uKeyPower,uFillPower;
uniform int uSteps;
uniform vec3 uCamera,uViewDirection,uKey,uFill,uKeyColor,uFillColor,uKeyX,uKeyY,uFillX,uFillY;
uniform mat3 uEyeToHead;
uniform vec2 uKeySize,uFillSize;
uniform vec2 uUpper[17],uLower[17];
uniform sampler2D uStructure,uFiber,uPigment,uLut,uLashShadow;
uniform float uLashBound;
const float PI=3.14159265359, IR=5.82, LIMBUS=5.8;

float conicRoot(vec3 o,vec3 d,float apex,float radius,float shape){
  float w=apex-o.z, k=1.0+shape;
  float a=dot(d.xy,d.xy)+k*d.z*d.z;
  float b=dot(o.xy,d.xy)-k*w*d.z+radius*d.z;
  float c=dot(o.xy,o.xy)+k*w*w-2.0*radius*w;
  float disc=b*b-a*c;
  if(disc<0.0)return -1.0;
  float h=sqrt(disc), t0=(-b-h)/a, t1=(-b+h)/a;
  return t0>.00001?t0:t1;
}
vec3 conicNormal(vec3 p,float apex,float radius,float shape){return normalize(vec3(p.xy,radius-(1.0+shape)*(apex-p.z)));}
float fresnel(float cosine,float n){
  float c=clamp(cosine,0.0,1.0),t=sqrt(max(0.0,1.0-(1.0-c*c)/(n*n)));
  float s=(c-n*t)/max(.0001,c+n*t), p=(n*c-t)/max(.0001,n*c+t);
  return .5*(s*s+p*p);
}
vec2 polar(vec3 p){return vec2(fract(atan(p.y,p.x)/(2.0*PI)+1.0),clamp((length(p.xy)-uPupil)/(IR-uPupil),0.001,.999));}
float irisBase(float rr){return uIrisZ-.88*smoothstep(.67,1.0,rr/IR);}

// The surface is a solid with subtracted ellipsoidal voids and separate round tubes in front of it.
// A ray can intersect a bridge, pass beneath another one, and then hit a back wall.
vec3 field(vec3 p,float lod){
  float r=length(p.xy);vec2 uv=polar(p);
  vec4 terrain=textureLod(uStructure,uv,lod), fibers=textureLod(uFiber,uv,lod);
  float e=p.z-irisBase(r), top=terrain.r*.32-.10-.028*(1.0-smoothstep(.53,1.35,terrain.g*2.0)), z=e-top;
  float deep=.10+.35*terrain.b;
  float voidDist=(length(vec2(terrain.g*2.0,(z+.36*deep)/(.76*deep)))-1.0)*min(.14,deep*.76);
  float softness=max(.024-abs(z+voidDist),0.0);
  float wall=max(z,-voidDist)+softness*softness/.096;
  float tube=length(vec2(fibers.r*.23,z-(fibers.g*.22-.02)))-fibers.b*.065;
  float present=smoothstep(.01,.10,fibers.b);
  tube=mix(1.5,tube,present);
  float outEdge=r-(IR+.08),inner=uPupil-r;
  return vec3(max(min(wall,tube),max(inner,outEdge)),tube<wall?1.0:0.0,z);
}
vec3 fieldNormal(vec3 p,float eps,float lod){
  const vec2 k=vec2(1.0,-1.0);
  return normalize(k.xyy*field(p+k.xyy*eps,lod).x+k.yyx*field(p+k.yyx*eps,lod).x+k.yxy*field(p+k.yxy*eps,lod).x+k.xxx*field(p+k.xxx*eps,lod).x);
}
vec3 km(float absorb,float scatter,float amber){
  float f=clamp(amber,0.0,1.0)*11.0,i=floor(f),j=min(11.0,i+1.0);
  float x=(.5+clamp(absorb,0.0,1.0)*31.0)/32.0, y=.5+clamp(scatter,0.0,1.0)*13.0;
  return mix(textureLod(uLut,vec2(x,(y+i*14.0)/168.0),0.0).rgb,textureLod(uLut,vec2(x,(y+j*14.0)/168.0),0.0).rgb,f-i);
}
float lidHeight(vec2 lid[17],float x){
  float v=lid[0].y;
  for(int i=0;i<16;i++){
    float h=clamp((x-lid[i].x)/max(.001,lid[i+1].x-lid[i].x),0.0,1.0);
    v=mix(v,mix(lid[i].y,lid[i+1].y,h),step(lid[i].x,x));
  }return v;
}
float lidLight(vec3 point,vec3 light,bool key){
  vec3 p=uEyeToHead*point,l=uEyeToHead*light;
  vec3 hit=p+l*clamp((uLidDepth-p.z)/max(.16,l.z),0.0,6.0);
  float up=lidHeight(uUpper,hit.x),lo=lidHeight(uLower,hit.x),seam=mix(lo,up,.27);
  up=mix(up,seam,uClosure);lo=mix(lo,seam,uClosure);
  float open=smoothstep(lo-.40,lo+.5,hit.y)*(1.0-smoothstep(up-.55,up+.38,hit.y));
  if(uLashBound>.5 && l.z>.05){
    vec2 nearUV=(p.xy+l.xy*((9.0-p.z)/l.z))/vec2(22.,16.)+.5;
    vec2 farUV=(p.xy+l.xy*((12.7-p.z)/l.z))/vec2(22.,16.)+.5;
    vec4 nearMask=textureLod(uLashShadow,nearUV,0.),farMask=textureLod(uLashShadow,farUV,0.);
    float density=mix(key?nearMask.r:nearMask.b,key?farMask.g:farMask.a,clamp((p.z-9.)/3.7,0.,1.));
    open*=exp(-1.6*density);
  }
  return open;
}
float box(vec3 p,vec3 r,vec3 c,vec3 x,vec3 y,vec2 size){
  vec3 n=normalize(cross(x,y)); float div=dot(r,n);
  if(div<.035)return 0.0;
  float hit=dot(c-p,n)/div; if(hit<=0.0)return 0.0;
  vec3 w=p+r*hit-c;vec2 xy=vec2(dot(w,x),dot(w,y));
  vec2 edge=size*.5-abs(xy);
  vec2 feather=clamp(fwidth(xy)*1.3,size*.038,size*.085);
  vec2 window=smoothstep(-feather,feather,edge);
  return window.x*window.y*(.84+.16*clamp(.5-xy.y/max(1.0,size.y),0.0,1.0));
}
vec3 shadeTissue(vec3 p,vec3 f,vec3 lk,vec3 lf,float keyVis,float fillVis,float foot,float lod){
  vec2 uv=polar(p);vec4 pigment=textureLod(uPigment,uv,lod),struc=textureLod(uStructure,uv,lod),fiber=textureLod(uFiber,uv,lod);
  float tube=f.y, m=clamp(uMelanin+(pigment.r-.50)*.78-tube*(.018+.050*fiber.a)+pigment.b*.18,0.0,1.0);
  float scatter=clamp(.16+.56*pigment.a+.17*pigment.g+.20*tube,0.0,1.0);
  vec3 diffuse=km(m,scatter,uAmber+.25*(pigment.g-.5));
  // Broadband scattering contribution calibrated visually against the portrait's brown irises.
  float deep=smoothstep(.48,.92,m),broad=dot(diffuse,vec3(.30,.52,.18));
  diffuse=mix(diffuse,vec3(1.03,1.0,.99)*broad*1.25,.78*deep);
  diffuse*=mix(.95,.47,m);
  // Local tissue filtering and deeper shadow improve the readability of the excavated wells.
  diffuse*=vec3(1.0,1.0-.17*pigment.b,1.0-.29*pigment.b);
  diffuse*=1.0+.30*(pigment.a-.48)+.14*(struc.a-.3);
  vec3 normal=fieldNormal(p,clamp(foot*.60,.016,.065),lod);
  normal=normalize(mix(normal,vec3(0,0,1),.17+.12*tube));
  float fromSurface=max(0.0,-f.z), ao=mix(1.0,.64,smoothstep(.05,.31,fromSurface));
  float finish=1.0-.77*smoothstep(.80,1.025,length(p.xy)/IR);
  finish*=mix(.53,1.0,smoothstep(.002,.116,uv.y));
  vec3 light=vec3((.19+.52*uAmbient)*ao)+uKeyColor*(.12+.88*max(0.0,dot(normal,lk)))*uKeyPower*.41*keyVis;
  light+=uFillColor*(.15+.85*max(0.0,dot(normal,lf)))*uFillPower*.30*fillVis;
  return diffuse*light*finish*ao;
}
vec3 anterior(vec3 back,vec3 ray,float foot,float lod){
  if(ray.z>-.045)return vec3(.024,.015,.012);
  float start=max(0.0,(uIrisZ+.34-back.z)/ray.z), end=(uIrisZ-1.45-back.z)/ray.z;
  vec3 o=back+ray*start;float far=end-start;
  if(far<=0.0)return vec3(.020,.013,.009);
  vec3 lk=normalize(uKey-o),lf=normalize(uFill-o);
  float vis=lidLight(o,lk,true), fillVis=lidLight(o,lf,false);
  vec3 pupil=vec3(.008,.0060,.0052)*(.75+.18*uAmbient);
  if(max(length(o.xy),length((o+ray*far).xy))<uPupil-.04)return pupil;
  float t=0.0,prev=0.0;vec3 f=vec3(1,0,0);bool hit=false;
  for(int i=0;i<84;i++){
    if(i>=uSteps || t>far)break;
    vec3 p=o+ray*t; f=field(p,lod);
    if(f.x<=.0055){hit=true;break;}
    prev=t;
    float rr=length(p.xy);
    float advance=clamp(f.x*.73,.009,.13);
    if(rr<uPupil-.06)advance=max(advance,min(.33,(uPupil-rr)*.78));
    t+=advance;
  }
  if(!hit){
    if(length((o+ray*min(far,t)).xy)<uPupil+.045)return pupil;
    return vec3(.032,.020,.014)*(.60+.4*vis);
  }
  for(int i=0;i<3;i++){float mid=(prev+t)*.5;if(field(o+ray*mid,lod).x>.0055)prev=mid;else t=mid;}
  vec3 p=o+ray*t; f=field(p,lod);
  vec3 shaded=shadeTissue(p,f,lk,lf,vis,fillVis,foot,lod);
  return mix(pupil,shaded,smoothstep(-foot,foot+.014,length(p.xy)-uPupil));
}
void main(){
  vec3 d=normalize(mix(eyePoint-uCamera,uViewDirection,uOrthographic));
  vec3 before=eyePoint-d*.4; float tf=conicRoot(before,d,uApex,7.8,-.26);
  vec3 front=tf>0.0?before+d*tf:eyePoint;
  vec3 norm=conicNormal(front,uApex,7.8,-.26), g=refract(d,norm,1.0/1.376);
  float tb=conicRoot(front+g*.0004,g,uBackApex,6.8,0.0);
  vec3 back=front+g*(tb+.0004);
  vec3 eyeColor=vec3(.041,.030,.026);
  float foot=clamp(length(fwidth(eyePoint.xy))*.7,.004,.12);
  if(tb>0.0 && back.z>uBackApex-6.8 && length(back.xy)<LIMBUS+.009){
    vec3 w=refract(g,conicNormal(back,uBackApex,6.8,0.0),1.376/1.336);
    eyeColor=anterior(back,w,foot,max(0.,log2(foot/.024)-.45));
  }
  vec3 reflected=reflect(d,norm),lk=normalize(uKey-front);float fr=fresnel(dot(-d,norm),1.336);
  float env=.19+.43*smoothstep(-.45,.82,(uEyeToHead*reflected).y);
  vec3 reflectedLight=vec3(.14,.16,.19)*env*uAmbient;
  reflectedLight+=uKeyColor*box(front,reflected,uKey,uKeyX,uKeyY,uKeySize)*uKeyPower*14.0*lidLight(front,lk,true);
  reflectedLight+=uFillColor*box(front,reflected,uFill,uFillX,uFillY,uFillSize)*uFillPower*3.4*lidLight(front,normalize(uFill-front),false);
  gl_FragColor=vec4(eyeColor*(1.0-fr)+reflectedLight*fr,1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`
