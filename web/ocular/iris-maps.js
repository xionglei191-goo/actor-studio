// Seeded rest-space material. Lengths in the feature generators are millimetres.
const TAU = Math.PI * 2
const REST = 2.15, EDGE = 5.82, WIDTH = 1024, HEIGHT = 160
const clamp = (x, a=0, b=1) => Math.min(b, Math.max(a, x))
const smooth = x => { x=clamp(x); return x*x*(3-2*x) }
const byte = x => Math.round(255*clamp(x))

function stream(seed) {
  let a = seed >>> 0
  return () => { a=(Math.imul(a,1664525)+1013904223)>>>0; return a/4294967296 }
}

function noise(x,y,period,seed) {
  const ix=Math.floor(x), iy=Math.floor(y), fx=smooth(x-ix), fy=smooth(y-iy)
  function hash(a,b) {
    let v=Math.imul((a%period+period)%period+19,374761393)^Math.imul(b+73,668265263)^seed
    v=Math.imul(v^(v>>>13),1274126177); return ((v^(v>>>16))>>>0)/4294967296
  }
  const p=hash(ix,iy)*(1-fx)+hash(ix+1,iy)*fx, q=hash(ix,iy+1)*(1-fx)+hash(ix+1,iy+1)*fx
  return p*(1-fy)+q*fy
}

function polarTexture(THREE, pixels, name) {
  const t=new THREE.DataTexture(pixels,WIDTH,HEIGHT,THREE.RGBAFormat)
  t.name=name; t.wrapS=THREE.RepeatWrapping; t.wrapT=THREE.ClampToEdgeWrapping
  t.magFilter=THREE.LinearFilter; t.minFilter=THREE.LinearMipmapLinearFilter; t.generateMipmaps=true
  t.needsUpdate=true; return t
}

export function makeIrisMaps(THREE, seed=7293) {
  const rand=stream(seed), n=WIDTH*HEIGHT, span=EDGE-REST
  const q=new Float32Array(n).fill(2.0), depth=new Float32Array(n).fill(.23)
  const dist=new Float32Array(n).fill(.23), fiberZ=new Float32Array(n), radius=new Float32Array(n)
  const tone=new Float32Array(n), veins=new Float32Array(n), pigmentSpots=new Float32Array(n)
  const collar=a=>.325+.15*(noise(a*7,1.2,7,seed+7)-.5)+.092*(noise(a*16,.2,16,seed)-.5)+.042*(noise(a*29,.7,29,seed+2)-.5)
  function stamp(a,v,pad,visit) {
    const arc=TAU*(REST+span*clamp(v)), px=pad*WIDTH/arc, py=pad*HEIGHT/span
    const cx=a*WIDTH-.5, cy=v*HEIGHT-.5
    for(let y=Math.max(0,Math.floor(cy-py));y<=Math.min(HEIGHT-1,Math.ceil(cy+py));y++) {
      for(let x=Math.floor(cx-px);x<=Math.ceil(cx+px);x++) {
        visit(y*WIDTH+((x%WIDTH+WIDTH)%WIDTH),(x-cx)*arc/WIDTH,(y-cy)*span/HEIGHT)
      }
    }
  }
  let crypts=0
  for(let i=0;i<134;i++) {
    const a=rand(), v=i<79?clamp(collar(a)+.23*rand()-.045,.12,.75):.13+.80*rand()
    const broad=rand()**1.6, rx=.045+.19*broad, ry=.086+.39*broad*rand()+.065*rand()
    const turn=(rand()-.5)*1.15, cs=Math.cos(turn), sn=Math.sin(turn), phase=rand()*TAU, d=.10+.28*rand()**1.6
    stamp(a,v,1.55*Math.max(rx,ry),(i,x,y)=>{
      const u=(cs*x+sn*y)/rx, w=(-sn*x+cs*y)/ry
      const edge=1+.074*Math.sin(phase+3*Math.atan2(w,u))+.042*Math.sin(phase+5*Math.atan2(w,u))
      const value=Math.sqrt(u*u+w*w)/edge
      if(value<q[i]) {q[i]=value;depth[i]=d}
    }); crypts++
  }
  function deposit(p,b,r,z,color,vessel=false) {
    const a=(p[0]+b[0])/2,v=(p[1]+b[1])/2, circumference=TAU*(REST+span*v)
    const dx=(b[0]-p[0])*circumference,dy=(b[1]-p[1])*span, len2=dx*dx+dy*dy
    stamp(a,v,Math.sqrt(len2)*.5+(vessel?.09:.15),(i,x,y)=>{
      const h=clamp((x*dx+y*dy)/Math.max(len2,1e-9)+.5)-.5
      const local=Math.hypot(x-dx*h,y-dy*h)
      if(vessel){veins[i]=Math.max(veins[i],1-smooth((local-r*.3)/Math.max(r,.004)));return}
      if(local-r < dist[i]-radius[i]){dist[i]=local;radius[i]=r;fiberZ[i]=z;tone[i]=color}
    })
  }
  let radial=0, arcs=0
  for(let i=0;i<262;i++) {
    const a=rand(), inner=i%4===0?rand()*.10:.07+rand()*.47
    const end=Math.min(.98,inner+.2+rand()*.56), lean=(rand()-.5)*.016, bend=(rand()-.5)*.015
    const wobble=rand()*TAU, lift=.027+rand()*.064, r=.010+rand()*.027, shade=rand(), isVessel=i%15===1
    const path=t=>[a+lean*t+bend*Math.sin(Math.PI*t)+.0023*Math.sin(7*t+wobble),inner+(end-inner)*t]
    let prev=path(0)
    for(let j=1;j<=24;j++){const t=j/24,b=path(t), bell=Math.sin(Math.PI*t);deposit(prev,b,r*(.25+.75*bell),-.019+lift*bell**2,shade,isVessel);prev=b}
    radial++
  }
  for(let i=0;i<59;i++){
    const a=rand(), length=.009+.042*rand(),offset=(rand()-.5)*.19, wave=(rand()-.4)*.072
    const r=.013+.031*rand(),lift=.046+.07*rand(),shade=.20+rand()*.65
    const path=t=>[a+t*length,collar(a+t*length)+offset+wave*Math.sin(Math.PI*t)+.016*Math.sin(4.5*t)]
    let prev=path(0)
    for(let j=1;j<=21;j++){const t=j/21,b=path(t),bell=Math.sin(Math.PI*t);deposit(prev,b,r*(.35+.65*bell),-.015+lift*bell,shade);prev=b}
    arcs++
  }
  for(let i=0;i<53;i++){
    const a=rand(), v=.32+.58*rand(), rad=.023+.08*rand(), opacity=.12+.77*rand()
    stamp(a,v,rad*1.3,(j,x,y)=>{pigmentSpots[j]=Math.max(pigmentSpots[j],(1-smooth(Math.hypot(x,y*.9)/rad))*opacity)})
  }
  const struct=new Uint8Array(n*4),fiber=new Uint8Array(n*4),pigment=new Uint8Array(n*4)
  for(let y=0;y<HEIGHT;y++)for(let x=0;x<WIDTH;x++){
    const i=y*WIDTH+x,k=i*4, a=(x+.5)/WIDTH,v=(y+.5)/HEIGHT
    const moss=noise(a*35,v*9,35,seed+1), cloud=noise(a*12,v*3,12,seed+8)
    const small=noise(a*197,v*20,197,seed+3), warp=a+.010*(moss-.5)+.008*(cloud-.5)
    const needles=noise(warp*243,v*5,243,seed+9), fine=noise(warp*438,v*24,438,seed+4)
    const stream=1-Math.abs(2*noise((warp+.006*(small-.5))*89,v*6.3,89,seed+15)-1)
    const ridges=stream**3*(.25+.75*moss),granules=noise(a*317,v*83,317,seed+17)
    const col=Math.exp(-Math.pow((v-collar(a))/.067,2))
    const h=.062*(moss-.5)+.041*(small-.5)+.044*(needles-.5)+.076*col+.027*(fine-.5)+.047*(ridges-.29)+.014*(granules-.5)
    struct[k]=byte((h+.10)/.32);struct[k+1]=byte(q[i]/2);struct[k+2]=byte((depth[i]-.10)/.35);struct[k+3]=byte(col)
    fiber[k]=byte(dist[i]/.23);fiber[k+1]=byte((fiberZ[i]+.02)/.22);fiber[k+2]=byte(radius[i]/.065);fiber[k+3]=byte(tone[i])
    pigment[k]=byte(.06+.42*cloud+.23*needles+.12*fine+.22*(1-ridges)+.30*pigmentSpots[i]);pigment[k+1]=byte(.09+.46*moss+.25*small+.14*col+.07*granules)
    pigment[k+2]=byte(veins[i]);pigment[k+3]=byte(.07+.33*needles+.24*fine+.13*small+.26*ridges)
  }
  return {structure:polarTexture(THREE,struct,'Iris cavity and surface field'),fibers:polarTexture(THREE,fiber,'Iris suspended tubes'),
    pigment:polarTexture(THREE,pigment,'Iris pigment and small vessels'),stats:{width:WIDTH,height:HEIGHT,crypts,radialPaths:radial,collagenArcs:arcs,restPupilRadius:REST}}
}

// Finite two-flux layers over a dark substrate. Pigment/scatter coefficients are appearance priors.
function slab(absorption,scattering,thickness,ground) {
  const a=1+absorption/scattering,b=Math.sqrt(a*a-1),z=Math.min(20,b*scattering*thickness)
  const sh=Math.sinh(z), denom=a*sh+b*Math.cosh(z), r=sh/denom, t=b/denom
  return r+t*t*ground/(1-r*ground)
}
const gaussian=(x,c,w)=>Math.exp(-.5*((x-c)/w)**2)

export function makePigmentLUT(THREE) {
  const m=32,s=14,warm=12, pixels=new Uint8Array(m*s*warm*4)
  const wavelengths=[];let wp=[0,0,0]
  for(let l=405;l<=705;l+=10){
    const x=1.045*gaussian(l,599,35)+.357*gaussian(l,445,19)-.067*gaussian(l,503,22)
    const y=.82*gaussian(l,563,45)+.24*gaussian(l,529,19),z=1.57*gaussian(l,445,25)+.36*gaussian(l,466,20)
    wavelengths.push([l,x,y,z]);wp[0]+=x;wp[1]+=y;wp[2]+=z
  }
  for(let h=0;h<warm;h++)for(let j=0;j<s;j++)for(let i=0;i<m;i++){
    const mel=i/(m-1),sc=j/(s-1),amber=h/(warm-1);let X=0,Y=0,Z=0
    for(const [l,x,y,z] of wavelengths){
      const eum=Math.exp(-(l-500)/105), pheo=Math.exp(-(l-480)/57)
      const pigment=.07+mel*(.53+3.95*eum*(1-.48*amber)+3.7*pheo*amber)
      const scatter=(.32+1.15*sc)*Math.pow(540/l,3.2)
      const stroma=slab(.08+mel*.53*eum,scatter,.70,.011)
      const refl=slab(pigment,.26+.32*sc,.25+mel*.37,stroma)
      X+=x*refl;Y+=y*refl;Z+=z*refl
    }
    X=.95047*X/wp[0];Y/=wp[1];Z=1.08883*Z/wp[2]
    const k=4*(i+m*(j+s*h));pixels[k]=byte(3.2406*X-1.5372*Y-.4986*Z);pixels[k+1]=byte(-.9689*X+1.8758*Y+.0415*Z)
    pixels[k+2]=byte(.0557*X-.204*Y+1.057*Z);pixels[k+3]=255
  }
  const lut=new THREE.DataTexture(pixels,m,s*warm,THREE.RGBAFormat);lut.name='Layered iris spectral reflectance'
  lut.magFilter=THREE.LinearFilter;lut.minFilter=THREE.LinearFilter;lut.needsUpdate=true;return lut
}
