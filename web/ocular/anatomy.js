import {createEyelidMaterial} from './skin-material.js'
import {createOcularHair} from './hair.js'

// Parametric left eye in millimetres. Nasal is -X, temporal +X, the cornea faces +Z.
// The material coordinates of the upper lid are measured in extension so its skin can fold.
const TAU = Math.PI * 2
const R = 12, LIMBUS = 5.8, RC = 7.8, Q = -.26
const clamp = (x, a, b) => Math.max(a, Math.min(b, x))
const mix = (a, b, t) => a + (b - a) * t
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t) }
const gauss = x => Math.exp(-x * x)
const srgb = v => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4
const conicSag = r2 => r2 / (RC * (1 + Math.sqrt(Math.max(0, 1 - (1 + Q) * r2 / (RC * RC)))))
const APEX = Math.sqrt(R * R - LIMBUS * LIMBUS) + conicSag(LIMBUS * LIMBUS)

function seeded(seed) {
  let s = seed >>> 0
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296 }
}

// Intersect a head-space +Z line with the rotated conicoid. This accounts for the
// eccentric corneal bulge when a person closes the lids while looking to the side.
function cornealContact(sideSign) {
  const linear=2*RC-2*(1+Q)*APEX,constant=(1+Q)*APEX*APEX-2*RC*APEX
  const join=Math.sqrt(R*R-LIMBUS*LIMBUS)
  let nx=0,ny=0,nz=1,A=1+Q
  return {
    active:false,
    set(yaw,pitch){
      nx=sideSign*Math.sin(yaw)*Math.cos(pitch);ny=Math.sin(pitch);nz=Math.cos(yaw)*Math.cos(pitch)
      A=1+Q*nz*nz;this.active=Math.abs(yaw)+Math.abs(pitch)>.001
    },
    fit(x,y,z,padding,mobility=1){
      if(!this.active||Math.abs(x)>13.4||Math.abs(y)>13.4)return z
      const r2=x*x+y*y
      if(r2>R*R+8)return z
      const sphere=Math.sqrt(Math.max(0,R*R-r2)),radial=nx*x+ny*y
      const B=nz*(2*Q*radial+linear),C=r2+Q*radial*radial+linear*radial+constant
      const discriminant=B*B-4*A*C
      let front=sphere
      if(discriminant>=0){
        const cap=(-B+Math.sqrt(discriminant))/(2*A)
        if(radial+nz*cap>=join-.00001)front=Math.max(front,cap)
      }
      const cosRotated=(radial+nz*sphere)/R
      const stiffness=2*R*R/(6.35*6.35),obliquity=Math.max(.58,sphere/R)
      const movement=1.03*(Math.exp(-stiffness*(1-cosRotated))-Math.exp(-stiffness*(1-sphere/R)))/obliquity
      return Math.max(z+mobility*movement,front+padding)
    }
  }
}

// Both eyes of reference/model.png, reflected nasal-to-temporal, scaled to 28.15 mm.
// The two lids have different peaks and share their measured commissures.
function measuredCurve(points) {
  const slope=points.slice(1).map(([x,y],i)=>(y-points[i][1])/(x-points[i][0]))
  const tangent=points.map((_,i)=>{
    if(i===0)return slope[0]
    if(i===points.length-1)return slope.at(-1)
    const a=slope[i-1],b=slope[i]
    return a*b>0?2*a*b/(a+b):0
  })
  return x=>{
    if(x<=points[0][0])return points[0][1]
    let i=0
    while(i<points.length-2&&points[i+1][0]<x)i++
    const [xa,ya]=points[i],[xb,yb]=points[i+1],h=xb-xa,t=clamp((x-xa)/h,0,1)
    return (1-t)*(1-t)*((1+2*t)*ya+t*h*tangent[i])+t*t*((3-2*t)*yb+(t-1)*h*tangent[i+1])
  }
}
const restUpper=measuredCurve([[-14.15,-4.78],[-12.28,-2.48],[-8.18,.95],[-2.60,3.53],[2.95,4.12],[8,3.20],[11.1,1.56],[12.76,.21],[14,-1.00]])
const restLower=measuredCurve([[-14.15,-4.78],[-12.32,-5.00],[-8.72,-4.84],[-3.70,-4.96],[1.55,-5.03],[6.38,-4.49],[9.58,-3.67],[11.78,-2.64],[14,-1.00]])

function contour(x, blink, pitch) {
  const t=clamp((x+14.15)/28.15,0,1),h=Math.max(0,4*t*(1-t))**.81
  const inner=Math.max(0,x+14.15),outer=Math.max(0,14-x)
  // Round the last fraction of each commissure without moving the measured lid landmarks.
  const rounding=h===0?0:.99*Math.sqrt(inner)*Math.max(0,1-inner/1.79)**3
    +.64*Math.sqrt(outer)*Math.max(0,1-outer/1.16)**3
  const up=restUpper(x)+rounding,low=restLower(x)-.68*rounding
  const follow=clamp(pitch,-.58,.58)
  const chord=mix(-4.78,-1,t)
  const seal=chord-(1.63+.18*Math.sin(t*Math.PI))*h+.61*follow*h
  const canthusMove=blink*(.83*gauss((x+14.15)/4.3)-.36*gauss((x-14)/5.0))
  const upperTravel=blink+blink*(1-blink)*(.095+.16*(.5-t))
  const lowerTravel=blink*(.63+.37*blink)
  return [mix(up+3.10*follow*h,seal,upperTravel)+canthusMove,mix(low+1.03*follow*h,seal,lowerTravel)+canthusMove,h]
}

function smoothMax(a, b, k) {
  const h = Math.max(k - Math.abs(a - b), 0) / k
  return Math.max(a, b) + h * h * k * .25
}

function orbitalPlane(x,y) {
  const t=clamp((x+14.15)/28.15,0,1)
  const nasal=2.75*gauss((x+17.5)/7.8)*gauss((y-1)/18.5)
  const brow=2.30*gauss((y-12.9-1.2*Math.sin(Math.PI*t))/5.8)*gauss(x/16.5)
  const cheek=2.35*gauss((y+13.8+.13*x)/8.8)*gauss((x-2)/20.5)
  const envelope=1.95*gauss((x-.7)/15.1)*gauss((y-5.5)/7.7)
    +1.45*gauss((x-.8)/14.3)*gauss((y+8.2)/6.0)
  return 7.55+nasal+brow+cheek+envelope-.0019*x*x
}

// Skin tension distributes the projected corneal prominence past the geometric limbus.
function lidGlobe(x,y) {
  const sphere=Math.sqrt(Math.max(0,R*R-x*x-y*y))
  return sphere+1.03*Math.exp(-2*R*R*(1-sphere/R)/(6.35*6.35))
}

function support(x, y) {
  return smoothMax(lidGlobe(x,y),orbitalPlane(x,y)-.07,1.45)
}

function foldDistance(x) {
  const t=clamp((x+14.15)/28.15,0,1)
  return .41+1.80*smooth(.035,.42,t)-.91*smooth(.72,1,t)+.14*Math.sin(2.1*Math.PI*t)
}

// The tensioned upper lid joins the whole orbital sheet. Its support declines smoothly
// in both tangent directions, even at the canthi. Only the raised optical cap constrains
// the mobile plate from behind; the rest of its curvature is set by the orbital bed.
function extendedPlate(x,y,orbit) {
  const medialAxis=(x+.66+.09*y)/10.30
  const verticalAxis=(y+.70-.055*x)/7.45
  const guide=orbit+4.13*Math.exp(-medialAxis*medialAxis-verticalAxis*verticalAxis)
  const r2=x*x+y*y
  const globe=r2<LIMBUS*LIMBUS?APEX-conicSag(r2):Math.sqrt(Math.max(0,R*R-r2))
  return smoothMax(guide,globe+.43,.48)
}

function upperSheetDepth(x,y,rim,edgeZ,base,orbit,blink) {
  const dy=Math.max(0,y-rim)
  const weight=(.05+.82*smooth(.06,.99,blink))*gauss(dy/12.1)
  const guide=extendedPlate(x,y,orbit)
  const atRim=extendedPlate(x,rim,orbitalPlane(x,rim))
  return mix(base,guide+(edgeZ-atRim)*Math.exp(-dy/1.95),weight)
}

function marginSection(x,upper,edges,v,out,blink=0) {
  const t=clamp((x+14.15)/28.15,0,1),h=edges[2],rim=edges[upper?0:1]
  const rolled=smooth(.36,.985,blink)
  const medial=h>0?.29*smooth(0,1.12,x+14.15)*gauss((x+13.50)/2.75):0
  const cuff=Math.min(1,h+medial)
  const rimWidth=(upper?.39+.12*gauss((t-.64)/.36):.33+.22*gauss((t-.43)/.27))*(1-.72*rolled)
  const rise=(upper?.76:.60)*(.77+.23*gauss((t-.53)/.41))*cuff*(1-.81*rolled)
  const a=Math.PI*.5*v
  out[0]=x
  out[1]=rim+(upper?1:-1)*cuff*rimWidth*(.16*v+.84*(1-Math.cos(a)))
  out[2]=support(x,rim)+(.105+.36*rolled)*h+rise*(.10*v+.90*Math.sin(a))
  return out
}

const sectionBuffer=[0,0,0]
function tissue(x, distance, upper, blink, pitch, out) {
  const sign = upper ? 1 : -1
  const edges = contour(x, blink, pitch), h = edges[2]
  const rim = edges[upper ? 0 : 1]
  const restRim = contour(x, 0, 0)[upper ? 0 : 1]
  const t=clamp((x+14.15)/28.15,0,1),fold=foldDistance(x)
  const margin=marginSection(x,upper,edges,1,sectionBuffer,blink)
  const marginSpan=sign*(margin[1]-rim),edgeZ=margin[2]
  const mobile=upper?1-.76*smooth(fold*.51,fold+2.20,distance)-.24*smooth(fold+1.8,9.1,distance)
    :Math.exp(-Math.pow(distance/4.8,1.38))
  let y=restRim+(rim-restRim)*mobile+sign*(distance+marginSpan)
  const folded=1-smooth(.10,.96,blink)
  const crease=fold+.30*blink+.76*blink*blink
  const cover=h*smooth(.035,.21,t)*(1-smooth(.88,1,t))
  if(upper)y-=.125*cover*folded*gauss((distance-crease-.65)/.83)
  const orbit=orbitalPlane(x,y)
  // A horizontally extended sheet of orbital tissue backs the thin mobile lid.
  // Its surface bridges the sphere into the brow and cheek before the globe's silhouette.
  const coverThickness=(upper?.53:.49)+.14*h
  const envelope=smoothMax(lidGlobe(x,y)+coverThickness,orbit,2.3)
  const edgeY=margin[1],boundary=smoothMax(lidGlobe(x,edgeY)+coverThickness,orbitalPlane(x,edgeY),2.3)
  let z=envelope+(edgeZ-boundary)*Math.exp(-distance/1.75)
  const anchored=smooth(0,.37,distance)
  if (upper) {
    z=upperSheetDepth(x,y,margin[1],edgeZ,z,orbit,blink)
    // Muscle and septal fat drape over the superior plate. The crease is measured
    // in projected anatomical distance from the rim, not a fixed row of the surface grid.
    const arch=Math.max(0,Math.sin(Math.PI*t))**.91
    const foldHeight=mix(fold+.32,.56+5.52*arch+.23*Math.sin(2*Math.PI*t),blink)
    const foldLine=rim+foldHeight+.16*blink*Math.sin(.31*x+.65)
    const d=y-foldLine, partial=4*blink*(1-blink)
    const localFold=.9+.11*Math.sin(.46*x+.28)+.055*Math.sin(.92*x)
    const tuck=(.138+.255*folded+.04*partial)*localFold*gauss(d/(.335+.085*blink))
    const lip=(.078+.25*folded+.035*partial)*gauss((d-.69-.09*blink)/(.92+.18*blink))
    const plateLip=.125*h*gauss((y-rim-1.0)/1.15)
    const nasalPocket=.47*gauss((x+5.7)/6.35)*gauss((y-6.3-.07*x)/3.72)
    const temporalPocket=.30*gauss((x-6.7)/5.7)*gauss((y-7.8+.075*x)/3.8)
    const septumShadow=.12*gauss((x+3.4)/9.3)*gauss((d-2.75+.04*x)/1.37)
    z+=anchored*(cover*(lip-tuck)+plateLip+h*(nasalPocket+temporalPocket-septumShadow))
    z+=anchored*.32*gauss((x+12.10+.32*distance)/3.42)*gauss((distance-2)/2.5)
    const dy=y-margin[1],extended=blink*blink
    // Relative section depths were checked against the closed Lee Perry-Smith scan
    // (assets/ocular/lee-perry-smith/source.json). Preserve this person's canthi;
    // the donor informs only the weaker nasal rise and fuller superior temporal bed.
    const thinnerNasal=.44*gauss((x+5.7)/5.6)*(1-Math.exp(-Math.max(0,dy)/1.65))*gauss((dy-4.3)/4.25)
    const outerSeptum=.68*gauss((x-5.95)/6.05)*smooth(2.7,8.15,dy)*gauss((dy-8.15)/4.6)
    z+=anchored*extended*(outerSeptum-thinnerNasal)
    const offCentre=.049*gauss((x+5.6-1.42*dy)/.34)*gauss((dy-1.38)/1.17)
      +.042*gauss((x-2.9-1.05*dy+.13*dy*dy)/.32)*gauss((dy-1.19)/1.03)
      +.046*gauss((x-6.7-.56*dy)/.37)*gauss((dy-1.64)/1.59)
    z-=anchored*extended*offCentre
    const lowerBranch=gauss((x+5.3)/6.2)*(.040+.084*blink)*gauss((d+1.50+.035*x+.28*Math.sin(.43*x))/.40)
    const tailBranch=gauss((x-9.1)/4.1)*(.068+.028*blink)*gauss((d-1.29-.15*(x-8.2))/.48)
    z-=anchored*(lowerBranch+tailBranch)
  } else {
    const roll=1.14+.72*t+.12*Math.sin(x*.34)
    z+=anchored*h*(.185*gauss((distance-roll)/1.24)-.095*gauss((distance-roll-1.34)/.84)
      -.13*gauss((distance-5.5-.15*x)/2.3))
  }
  z=mix(orbit,z,smooth(0,.30,h))
  // The medial canthal fold belongs to the orbit and continues into both skin sheets.
  const tendon=x-(-13.55+.42*(y+4.1)+.44*Math.tanh((y+3.0)/3.1))
  const innerTuck=gauss((y+2.15)/4.45)*(.88+.12*blink)
  z+=anchored*innerTuck*(.225*gauss((tendon+.54)/1.48)-.083*gauss((tendon-.48)/.79))
  const tail=gauss((x-12.6)/6.6), inner=gauss((x+7.9)/4.6)
  if(upper){
    z-=anchored*tail*(.29+.71*folded)*.070*gauss((distance-2.21-.24*(x-8)-.19*Math.sin(x*.54))/.50)
    z-=anchored*inner*(.28+.72*folded)*.047*gauss((distance-1.25+.09*(x+8))/.35)
  }else{
    z-=tail*.077*gauss((distance-2.9-.23*(x-8)-.20*Math.cos(x*.58))/.42)
    z-=tail*.058*gauss((distance-4.5-.36*(x-10))/.48)
  }
  out[0] = x; out[1] = y; out[2] = z
  return out
}

function dataTexture(T, array, size, height = size, color = false) {
  const t = new T.DataTexture(array, size, height, T.RGBAFormat)
  t.colorSpace = color ? T.SRGBColorSpace : T.NoColorSpace
  t.wrapS = t.wrapT = T.RepeatWrapping
  t.magFilter = T.LinearFilter; t.minFilter = T.LinearMipmapLinearFilter
  t.generateMipmaps = true; t.anisotropy = 8; t.needsUpdate = true
  return t
}

function skinMicrostructure(T, seed) {
  const size = 512, length = size * size, height = new Float32Array(length), pigment = new Float32Array(length)
  const rand = seeded(seed), pitch = 12.8 / size
  for (let i = 0; i < 2150; i++) {
    const x = rand() * size, y = rand() * size
    const radius = (.035 + .084 * rand() ** 1.65) / pitch
    const stretch = .72 + .60 * rand(), angle = .4 + .42 * Math.sin(x * .015) + .7 * rand()
    const c = Math.cos(angle), s = Math.sin(angle), depth = .0040 + .0125 * rand() ** 1.5
    const rad = Math.ceil(radius * Math.max(1, stretch) * 2.7)
    for (let j = -rad; j <= rad; j++) for (let k = -rad; k <= rad; k++) {
      const dx = Math.floor(x) + k - x, dy = Math.floor(y) + j - y
      const a = (dx * c + dy * s) / (radius * stretch), b = (-dx * s + dy * c) / radius
      const d = a * a + b * b
      const ind = ((Math.floor(y) + j + size) & 511) * size + ((Math.floor(x) + k + size) & 511)
      height[ind] += depth * (-Math.exp(-d * 1.42) + .095 * Math.exp(-((Math.sqrt(d) - 1.22) ** 2) * 5.2))
      pigment[ind] += Math.exp(-d * 1.8) * (.65 + .21 * Math.sin(i))
    }
  }
  // Shallow irregular dermatoglyphics. All dimensions are in millimetres, independent of camera zoom.
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = x / size, v = y / size
    const a = TAU * (u * 31 + v * 14) + .54 * Math.sin(TAU * (4 * u - 2 * v)) + .35 * Math.sin(TAU * (u + 5 * v))
    const b = TAU * (v * 24 - u * 9) + .90 * Math.sin(TAU * (2 * u + 3 * v))
    height[y * size + x] -= .00155 * Math.pow(.5 + .5 * Math.cos(a), 6) + .00095 * Math.pow(.5 + .5 * Math.cos(b), 5)
  }
  const normal = new Uint8Array(length * 4), albedo = new Uint8Array(length * 4), rough = new Uint8Array(length * 4)
  for (let y = 0, i = 0; y < size; y++) for (let x = 0; x < size; x++, i++) {
    const gx = (height[y * size + ((x + 1) & 511)] - height[y * size + ((x - 1) & 511)]) / (2 * pitch)
    const gy = (height[((y + 1) & 511) * size + x] - height[((y - 1) & 511) * size + x]) / (2 * pitch)
    const s = 1 / Math.hypot(gx, gy, 1), a = i * 4
    normal[a] = Math.round(127.5 * (1 - gx * s)); normal[a + 1] = Math.round(127.5 * (1 - gy * s)); normal[a + 2] = Math.round(127.5 * (1 + s)); normal[a + 3] = 255
    const spot = pigment[i], grain = rand() - .5, vario = 2.4 * Math.sin(TAU * (x / size * 2 + y / size)) * Math.cos(TAU * y / size * 3)
    albedo[a] = clamp(247 + vario - spot * 4.0 + grain * 2, 226, 255)
    albedo[a + 1] = clamp(245 + vario - spot * 5.2 + grain * 2, 222, 255)
    albedo[a + 2] = clamp(244 + vario - spot * 4.8 + grain * 2, 220, 255); albedo[a + 3] = 255
    rough[a] = 255; rough[a + 1] = clamp(219 + 11 * spot + vario * 2 + grain * 6, 196, 245); rough[a + 2] = 0; rough[a + 3] = 255
  }
  return {normal: dataTexture(T, normal, size), map: dataTexture(T, albedo, size, size, true), roughness: dataTexture(T, rough, size)}
}

function scleralAtlas(T, seed) {
  const W = 768, H = 384, pix = new Uint8Array(W * H * 4), veins = new Float32Array(W * H)
  const rand = seeded(seed)
  function deposit(x, y, radius, strength) {
    const ix = Math.floor(x), iy = Math.floor(y), r = Math.ceil(radius * 2.0)
    for (let j = -r; j <= r; j++) for (let k = -r; k <= r; k++) {
      if (iy + j < 0 || iy + j >= H) continue
      const a = (ix + k - x) / radius, b = (iy + j - y) / radius
      const id = (iy + j) * W + ((ix + k + W * 2) % W)
      veins[id] = Math.max(veins[id], strength * Math.exp(-(a * a + b * b) * 1.4))
    }
  }
  for (let j = 0; j < 119; j++) {
    const root = rand() * W, end = (.02 + rand() * .30) * H, start = (.42 + rand() * .50) * H
    const drift = (rand() - .5) * 91, phase = rand() * TAU, width = .45 + .8 * rand()
    const branches = j % 3 === 0 ? 2 : 1
    for (let branch = 0; branch < branches; branch++) {
      for (let i = branch ? 35 : 0; i <= 100; i++) {
        const t = i / 100
        const x = root + drift * t + Math.sin(phase + t * 10.4) * (2.5 + t * 4.5) + 2 * Math.sin(phase * 2 + t * 23) + (branch ? (t - .35) * 25 : 0)
        deposit(x, mix(start, end, t), width * (1 - .42 * t) * (branch ? .70 : 1), (.38 + .36 * Math.cos(j) ** 2) * (1 - .57 * t))
      }
    }
  }
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
    const a = x / W * TAU, v = y / (H - 1)
    const per = smooth(.055, .36, v), pink = per * (.24 + .76 * Math.cos(a) ** 4)
    const limbus = 12.5 * Math.exp(-v * v / .0025), blue = 2.9 * Math.sin(a * 2.5 + v * 6)
    const vein = veins[i] * smooth(.009,.13,v), noise = rand() * .7-.35
    pix[i*4] = clamp(211 + 8* pink - limbus - vein*6 + noise,0,255)
    pix[i*4+1] = clamp(203 - 9* pink - limbus - vein*45 + blue*.25,0,255)
    pix[i*4+2] = clamp(197 - 10*pink - limbus*.74 - vein*37 + blue,0,255); pix[i*4+3] = 255
  }
  return dataTexture(T, pix, W, H, true)
}

function grid(T, nx, ny, reverse, dynamic = true) {
  const count = nx * ny
  const geom = new T.BufferGeometry(), pos = new Float32Array(count * 3), uv = new Float32Array(count * 2)
  const color = new Float32Array(count * 3), index = []
  for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const a = j * nx + i, b = a + nx
    if (reverse) index.push(a,b,a+1,b,b+1,a+1)
    else index.push(a,a+1,b,b,a+1,b+1)
  }
  const attrib = new T.BufferAttribute(pos,3)
  if (dynamic) attrib.setUsage(T.DynamicDrawUsage)
  geom.setAttribute('position',attrib);geom.setAttribute('uv',new T.BufferAttribute(uv,2));geom.setAttribute('color',new T.BufferAttribute(color,3));geom.setIndex(index)
  return {geom,pos,uv,color,nx,ny}
}

function colorAt(arr, i, red, green, blue) {
  arr[i] = srgb(clamp(red,0,255));arr[i+1] = srgb(clamp(green,0,255));arr[i+2] = srgb(clamp(blue,0,255))
}

function positionsChanged(mesh) {
  mesh.geom.attributes.position.needsUpdate=true
  mesh.geom.computeVertexNormals()
}

function makeSclera(T, atlas, sideSign) {
  const gridMesh = grid(T, 129, 52, true, false), {nx,ny,pos,uv,color} = gridMesh
  const theta0 = Math.asin(LIMBUS / R)
  for (let j=0; j<ny; j++) for (let i=0; i<nx; i++){
    const u=i/(nx-1),t=j/(ny-1),a=u*TAU,t0=mix(theta0,Math.PI-.0001,t),k=j*nx+i
    const radial=R*Math.sin(t0)
    pos[k*3]=radial*Math.cos(a);pos[k*3+1]=radial*Math.sin(a);pos[k*3+2]=R*Math.cos(t0)
    uv[k*2]=u;uv[k*2+1]=Math.sqrt(t);color.set([1,1,1],k*3)
  }
  positionsChanged(gridMesh)
  const mat=new T.MeshPhysicalMaterial({map:atlas,roughness:.40,metalness:0,specularIntensity:.32,clearcoat:.30,clearcoatRoughness:.17})
  const uniforms={orbitRotation:{value:new T.Matrix3()},orbitSide:{value:sideSign},
    orbitEdges:{value:Array.from({length:33},()=>new T.Vector2())}}
  mat.onBeforeCompile=shader=>{
    Object.assign(shader.uniforms,uniforms)
    shader.vertexShader='varying vec3 scleralPoint;\n'+shader.vertexShader
    shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nscleralPoint = position;')
    shader.fragmentShader='varying vec3 scleralPoint; uniform vec2 orbitEdges[33]; uniform mat3 orbitRotation; uniform float orbitSide;\n'+shader.fragmentShader
    shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
      vec3 ep=orbitRotation*scleralPoint;
      float k=32.*clamp((ep.x*orbitSide+14.15)/28.15,0.0,1.0);int i=min(31,int(floor(k)));
      vec2 rim=mix(orbitEdges[i],orbitEdges[i+1],k-float(i));
      float shadow=.38*exp(-max(0.0,rim.x-ep.y)/1.42)+.13*exp(-max(0.0,ep.y-rim.y)/.73);
      diffuseColor.rgb *= vec3(1.0-shadow*.85,1.0-shadow,1.0-shadow*1.03);`)
  }
  return {mesh:new T.Mesh(gridMesh.geom,mat), uniforms}
}

function makePeriocularSkin(T, upper, material) {
  const m=grid(T,169,upper?83:59,!upper), tmp=[0,0,0]
  const field=new Float32Array(m.nx*m.ny*2)
  const rest=new Float32Array(m.nx*m.ny*3)
  const closed=new Float32Array(m.nx*m.ny*3)
  m.geom.setAttribute('skinBind',new T.BufferAttribute(rest,3))
  m.geom.setAttribute('skinClosed',new T.BufferAttribute(closed,3))
  for(let j=0;j<m.ny;j++) for(let i=0;i<m.nx;i++){
    const u=i/(m.nx-1),v=j/(m.ny-1),n=2*u-1,x=n*(24+19*Math.abs(n)**3.5)
    // The central 5.2 mm of open material can extend across twice that projected
    // distance during closure. Sample it densely enough to retain the fold profile.
    const w=clamp((v-.55)/.45,0,1)
    const d=upper?(v<.55?5.2*v/.55:5.2+32.8*(.13*w+.87*w*w)):36*(.195*v+.805*v*v)
    const k=j*m.nx+i
    field[k*2]=x;field[k*2+1]=d
    tissue(x,d,upper,1,0,tmp);m.uv[k*2]=(x+.13*Math.sin(tmp[1]*.21))/12.8;m.uv[k*2+1]=(tmp[1]+.15*Math.sin(x*.3))/12.8
    closed.set([x,tmp[1],tmp[1]-contour(x,1,0)[upper?0:1]],k*3)
    const h=contour(x,0,0)[2]
    const lid=h*Math.exp(-d/(upper?5:3.4)), border=h*Math.exp(-d/.85)
    const bruise=upper?0:gauss((d-4.8-.09*x)/3.1)*h*.50
    const blush=gauss((x+13)/6)*gauss((d-2)/7), uneven=1.50*Math.sin(x*.48+Math.sin(d*.72))+.8*Math.cos((x+1.1*d)*1.1)
    const browU=clamp((x+12)/29.5,0,1), browMid=11.85+2.05*Math.sin(Math.PI*browU*.98)-.36*browU
    marginSection(x,upper,contour(x,0,0),1,tmp)
    const restY=tmp[1]+(upper?d:-d)
    const brow=upper?smooth(0,.13,browU)*(1-smooth(.72,1,browU))*gauss((restY-browMid)/(1.18+.63*Math.sin(Math.PI*browU))):0
    const tarsus=upper?lid:lid*.48
    rest.set([x,restY,upper?d:-d],k*3)
    colorAt(m.color,k*3,194+uneven+1.4*tarsus+3*blush-5*bruise-4*border-43*brow,
      145+uneven-9*tarsus-6*blush-6*bruise-10*border-31*brow,123+uneven-6*tarsus-3*blush+bruise-6*border-23*brow)
  }
  const mesh=new T.Mesh(m.geom,material);mesh.name=upper?'Upper eyelid, supratarsal fold and brow':'Lower eyelid, tarsal roll and cheek'
  // Pre-sample a two-dimensional deformation grid. Its anatomical evaluation stays out of the render loop.
  const bSamples=[0,.25,.5,.75,1], pSamples=[-.58,0,.58], shapes=[]
  for (const pitch of pSamples) for (const blink of bSamples) {
    for(let k=0;k<field.length/2;k++){tissue(field[k*2],field[k*2+1],upper,blink,pitch,tmp);m.pos.set(tmp,k*3)}
    positionsChanged(m)
    shapes.push({position:m.pos.slice(),normal:m.geom.attributes.normal.array.slice()})
  }
  m.geom.attributes.normal.setUsage(T.DynamicDrawUsage)
  function update(blink,pitch,contact) {
    const b=Math.min(3,Math.floor(blink*4)), p=pitch<0?0:1
    const u=blink*4-b, v=clamp((pitch-pSamples[p])/(pSamples[p+1]-pSamples[p]),0,1)
    const a=shapes[p*5+b],c=shapes[p*5+b+1],e=shapes[(p+1)*5+b],f=shapes[(p+1)*5+b+1]
    const wa=(1-u)*(1-v),wc=u*(1-v),we=(1-u)*v,wf=u*v,n=m.geom.attributes.normal.array
    for(let k=0;k<n.length;k++){
      m.pos[k]=wa*a.position[k]+wc*c.position[k]+we*e.position[k]+wf*f.position[k]
      n[k]=wa*a.normal[k]+wc*c.normal[k]+we*e.normal[k]+wf*f.normal[k]
    }
    if(contact.active){
      for(let v=0;v<field.length/2;v++){
        const offset=v*3,d=field[v*2+1]
        if(d<15)m.pos[offset+2]=contact.fit(m.pos[offset],m.pos[offset+1],m.pos[offset+2],.19,1-smooth(4,11,d))
      }
      // A modifier drawing its own upper surface needs only the contact-fitted
      // source positions. Leave the other skin meshes on their normal path.
      if(!m.geom.userData.deferNormalsToModifier)m.geom.computeVertexNormals()
    }
    if(m.geom.userData.deferNormalsToModifier)m.geom.userData.contactNormalsPending=contact.active
    m.geom.attributes.normal.needsUpdate=true;m.geom.attributes.position.needsUpdate=true
  }
  return {mesh,update}
}

function makeMargin(T,upper,mat,follicles) {
  const m=grid(T,173,10,!upper),tmp=[0,0,0]
  for(let j=0;j<m.ny;j++)for(let i=0;i<m.nx;i++){
    const v=j/(m.ny-1),u=i/(m.nx-1),x=mix(-14.15,14,u),h=contour(x,0,0)[2],k=j*m.nx+i
    m.uv.set([u,v],k*2)
    let follicle=0
    for(const hair of follicles)if(Math.abs(hair.x-x)<.55){
      follicle=Math.max(follicle,gauss((hair.x-x)/(.105+1.20*hair.radius))*gauss((hair.offset-v)/.17))
    }
    const mucosa=1-smooth(.04,.57,v),grey=h*gauss((v-(upper?.65:.48))/.26)
    const rootPigment=upper?30:14
    colorAt(m.color,k*3,190-19*mucosa-(upper?37:12)*grey-rootPigment*follicle,
      144-26*mucosa-(upper?31:9)*grey-rootPigment*.87*follicle,125-11*mucosa-(upper?26:6)*grey-rootPigment*.69*follicle)
  }
  const mesh=new T.Mesh(m.geom,mat);mesh.name=upper?'Upper palpebral margin':'Lower palpebral margin'
  function update(b,pitch,contact){
    for(let i=0;i<m.nx;i++){
      const x=mix(-14.15,14,i/(m.nx-1)),edges=contour(x,b,pitch)
      for(let j=0;j<m.ny;j++){
        const v=j/(m.ny-1)
        marginSection(x,upper,edges,v,tmp,b)
        // A tiny overlap under the dry lid avoids a subpixel crack between two independently sampled meshes.
        tmp[1]+=(upper?1:-1)*.045*v**4*edges[2]
        tmp[2]=contact.fit(x,tmp[1],tmp[2],.145)
        m.pos.set(tmp,3*(j*m.nx+i))
      }
    }
    positionsChanged(m)
  }
  return {mesh,update}
}

// The lacrimal lake is a shallow fold continuous with the medial canthus. The temporal
// conjunctiva also covers the small interval where the aperture extends beyond the globe.
function makeConjunctiva(T, nasal, mat) {
  const m=grid(T,65,27,false)
  const rgba=new Float32Array(m.nx*m.ny*4)
  const left=nasal?-14.53:5.7, right=nasal?-5.5:14.31
  for(let j=0;j<m.ny;j++)for(let i=0;i<m.nx;i++){
    const u=i/(m.nx-1),v=j/(m.ny-1),k=j*m.nx+i
    const towardsSclera=nasal?u:1-u
    const plicaCenter=.335+.093*(v-.43)+.035*Math.sin(v*Math.PI)
    const fold=gauss((towardsSclera-plicaCenter-.046)/.061)*Math.sin(Math.PI*v)
    const tint=smooth(.10,nasal?.53:.45,towardsSclera)
    const lobe=nasal?gauss((u-.155-.077*v)/.14)*gauss((v-.39)/.37):0
    const vessels=nasal?lobe*(.5+.5*Math.cos(29*u+2.35*Math.sin(3.7*v)))**5:0
    const branch=nasal?0:gauss((v-.27-.38*towardsSclera-.035*Math.sin(13*towardsSclera))/.025)*gauss((towardsSclera-.33)/.22)
    colorAt(rgba,k*4,mix(nasal?174:192,211,tint)-5*fold+5*lobe-2*vessels,
      mix(nasal?112:155,202,tint)-11*fold+2*lobe-7*vessels-10*branch,mix(nasal?106:149,196,tint)-7*fold+3*lobe-5*vessels-7*branch)
    rgba[k*4+3]=1-smooth(.47,.94,towardsSclera)
    m.uv.set([towardsSclera,v],k*2)
  }
  m.geom.setAttribute('color',new T.BufferAttribute(rgba,4))
  function update(blink,pitch) {
    for(let i=0;i<m.nx;i++){
      const u=i/(m.nx-1),x=mix(left,right,u),s=nasal?u:1-u,[upper,lower]=contour(x,blink,pitch)
      for(let j=0;j<m.ny;j++){
        const v=j/(m.ny-1),cross=Math.sin(Math.PI*v)
        // Extend the vascular lining under the margin. The two surfaces have
        // different depths and a projected seam would otherwise open in oblique views.
        const overlap=(1-blink)*(.08+.25*(1-smooth(.07,.51,s)))
        const y=mix(lower-overlap,upper+overlap,v)
        const arc=.335+.093*(v-.43)+.035*Math.sin(v*Math.PI)
        const plica=nasal?(.255*gauss((s-arc)/.082)-.085*gauss((s-arc-.083)/.075))*cross:.05*gauss((s-.27)/.09)*cross
        // Broadly attached lobule and recessed lacrimal lake share one epithelial
        // sheet. Its height and colour meet the plica with no floating silhouette.
        const lobe=nasal?.225*gauss((s-.145-.085*v)/.150)*gauss((v-.36)/.39):0
        const lake=nasal?.125*gauss((s-.29-.055*v)/.105)*gauss((v-.63)/.32):0
        const bed=support(x,y),globe=Math.sqrt(Math.max(0,R*R-x*x-y*y))
        const inset=Math.min(nasal?.80:1.24,Math.max(0,bed-globe-.16)*(nasal?.26:.39))
          *smooth(.10,.43,s)*(1-smooth(.71,.99,s))*cross
        const z=bed-.023+(plica+lobe-lake-inset)*(1-blink)-.28*blink
        m.pos.set([x,y,z],(j*m.nx+i)*3)
      }
    }
    positionsChanged(m)
  }
  const mesh=new T.Mesh(m.geom,mat)
  mesh.name=nasal?'Medial canthus, lacrimal lake, embedded caruncle and plica':'Temporal bulbar conjunctiva'
  return {mesh,update}
}

function makeMeniscus(T, upper, mat){
  const m=grid(T,137,8,upper)
  for(let j=0;j<m.ny;j++)for(let i=0;i<m.nx;i++){
    const k=j*m.nx+i;m.color.set([1,1,1],k*3);m.uv.set([i/(m.nx-1),j/(m.ny-1)],k*2)
  }
  function update(blink,pitch,contact){
    for(let i=0;i<m.nx;i++){
      const u=i/(m.nx-1),x=mix(-14.05,13.88,u),[up,low,h]=contour(x,blink,pitch),rim=upper?up:low
      for(let j=0;j<m.ny;j++){
        const v=j/(m.ny-1),reservoir=gauss((u-.23)/.21),width=(upper?.134+.088*reservoir:.175+.11*reservoir+.046*gauss((u-.67)/.21))*h*(1-blink)
        const y=rim+(upper?-1:1)*(v*width-.023*h)
        // A concave liquid cross section rises toward both the lid and its contact with the globe.
        const z=Math.max(support(x,rim)+.026*h,support(x,y)+.027)
          +(.119*(1-v)**2+.030*v*v)*h*(1-blink)
        m.pos.set([x,y,contact.fit(x,y,z,.115)],(j*m.nx+i)*3)
      }
    }
    positionsChanged(m)
    mesh.visible=blink<.994
  }
  const mesh=new T.Mesh(m.geom,mat);mesh.name=upper?'Upper tear meniscus':'Lower tear meniscus';mesh.renderOrder=2
  return {mesh,update}
}

function makeConjunctivalMaterial(T) {
  const mat=new T.MeshPhysicalMaterial({vertexColors:true,transparent:true,roughness:.42,
    clearcoat:.22,clearcoatRoughness:.23,specularIntensity:.29})
  mat.onBeforeCompile=shader=>{
    shader.vertexShader='varying vec3 globeViewOrigin; varying float globeViewRadius; varying float innerCanthalU;\n'+shader.vertexShader
    shader.vertexShader=shader.vertexShader.replace('#include <project_vertex>',
      `#include <project_vertex>
       globeViewOrigin=(modelViewMatrix*vec4(0.,0.,0.,1.)).xyz;
       globeViewRadius=12.*length(modelViewMatrix[0].xyz); innerCanthalU=uv.x;`)
    shader.fragmentShader='varying vec3 globeViewOrigin; varying float globeViewRadius; varying float innerCanthalU;\n'+shader.fragmentShader
    shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',
      `#include <color_fragment>
       vec3 rayDir=isOrthographic?vec3(0.,0.,-1.):normalize(-vViewPosition);
       float impact=length(cross(globeViewOrigin+vViewPosition,rayDir))/globeViewRadius;
       // The vascular lining becomes opaque before the viewing ray can miss the scleral globe.
       float lining=smoothstep(.64,.97,impact)*(1.-smoothstep(.82,1.,innerCanthalU));
       diffuseColor.a=max(diffuseColor.a,lining);`)
  }
  return mat
}

export function createAnatomy(T, options={}) {
  const seed=Number.isFinite(options.seed)?options.seed>>>0:104771
  const sideSign=options.side==='right'||options.mirrorX===true?-1:1
  const group=new T.Group(),globe=new T.Group()
  group.name='Periocular anatomy, '+(sideSign<0?'right':'left');globe.name='Rotating globe, origin at anatomical centre';group.add(globe)
  const micro=skinMicrostructure(T,seed),atlas=scleralAtlas(T,(seed+9841)>>>0)
  const {material:hair,upper,lower,brow,browTexture}=createOcularHair(T,{seed,side:sideSign<0?'right':'left',contour,marginSection,tissue})
  const skinShading=createEyelidMaterial(T,micro,browTexture,options.skinMaps)
  const {mat:skin,key}=skinShading
  const margin=new T.MeshPhysicalMaterial({vertexColors:true,roughness:.55,clearcoat:.15,clearcoatRoughness:.31,specularIntensity:.33})
  const con=makeConjunctivalMaterial(T)
  const water=new T.MeshPhysicalMaterial({color:0xe1c8bd,roughness:.08,metalness:0,clearcoat:1,clearcoatRoughness:.075,
    specularIntensity:.95,transparent:true,opacity:.28,depthWrite:false})
  margin.name='Palpebral margin';con.name='Conjunctival epithelium';water.name='Tear meniscus';hair.name='Keratin shafts'
  const shell=makeSclera(T,atlas,sideSign);shell.mesh.name='Sclera, open anterior limbus';shell.mesh.receiveShadow=true;globe.add(shell.mesh)
  const top=makePeriocularSkin(T,true,skin),bottom=makePeriocularSkin(T,false,skin)
  const dynamic=[top,bottom,makeMargin(T,true,margin,upper.follicles),makeMargin(T,false,margin,lower.follicles),
    makeConjunctiva(T,true,con),makeConjunctiva(T,false,con),makeMeniscus(T,true,water),
    makeMeniscus(T,false,water),upper,lower,brow]
  for(const piece of dynamic){
    piece.mesh.frustumCulled=false;piece.mesh.scale.x=sideSign
    piece.mesh.castShadow=piece.mesh.material===skin||piece.mesh.material===hair
    piece.mesh.receiveShadow=piece.mesh.material!==water
    group.add(piece.mesh)
  }
  const euler=new T.Euler(0,0,0,'YXZ'),rotation=new T.Matrix4(),contact=cornealContact(sideSign)
  let b=NaN,yaw=NaN,pitch=NaN,disposed=false
  function setPose(p={}) {
    if(disposed)return
    const nextB=Number.isFinite(p.blink)?clamp(p.blink,0,1):Number.isFinite(b)?b:0
    const nextY=Number.isFinite(p.gazeYaw)?clamp(p.gazeYaw,-.74,.74):Number.isFinite(yaw)?yaw:0
    const nextP=Number.isFinite(p.gazePitch)?clamp(p.gazePitch,-.58,.58):Number.isFinite(pitch)?pitch:0
    if(nextB!==b||nextP!==pitch||nextY!==yaw){
      contact.set(nextY,nextP)
      for(const piece of dynamic)piece.update(nextB,nextP,contact)
    }
    if(nextY!==yaw||nextP!==pitch){
      rotation.makeRotationFromEuler(euler.set(-nextP,nextY,0,'YXZ'))
      shell.uniforms.orbitRotation.value.setFromMatrix4(rotation)
    }
    if(b!==nextB||pitch!==nextP){
      const edges=shell.uniforms.orbitEdges.value
      for(let i=0;i<edges.length;i++){
        const [hi,lo]=contour(mix(-14.15,14,i/(edges.length-1)),nextB,nextP)
        edges[i].set(hi,lo)
      }
    }
    b=nextB;yaw=nextY;pitch=nextP
    skinShading.setPose({blink:b,gazePitch:pitch})
  }
  function setLighting(p={}){
    const k=p.keyPosition
    if(k?.isVector3)key.value.copy(k)
    else if(Array.isArray(k))key.value.fromArray(k)
  }
  function getLidProfile(samples=17){
    const n=clamp(Math.floor(samples)||17,2,513)
    return Array.from({length:n},(_,i)=>{
      const x=sideSign>0?mix(-14.15,14,i/(n-1)):mix(-14,14.15,i/(n-1)),[upper,lower]=contour(x*sideSign,b,pitch)
      return {x,upper,lower}
    })
  }
  function getOcclusion(x,y){
    const local=x*sideSign
    if(local<=-14.15||local>=14)return 1
    const [upper,lower]=contour(local,b,pitch)
    return 1-smooth(-.15,.12,Math.min(upper-y,y-lower))
  }
  function getStats(){
    const counts=Object.fromEntries([shell,...dynamic].map(({mesh})=>[mesh.name,mesh.geometry.attributes.position.count]))
    return {units:'mm',side:sideSign<0?'right':'left',nasal:sideSign<0?'+X':'-X',globeRadius:R,limbusRadius:LIMBUS,cornealApex:APEX,
      apertureWidth:28.15,apertureHeight:contour(0,b,pitch)[0]-contour(0,b,pitch)[1],
      upperLashes:upper.count,lowerLashes:lower.count,browHairs:brow.count,skinMicrostructureMm:12.8,
      vertices:Object.values(counts).reduce((a,x)=>a+x,0),verticesByMesh:counts,blink:b,gazeYaw:yaw,gazePitch:pitch,disposed}
  }
  function dispose(){
    if(disposed)return
    disposed=true
    for(const piece of [shell,...dynamic]){piece.mesh.removeFromParent();piece.mesh.geometry.dispose()}
    for(const m of [skin,margin,con,water,hair,shell.mesh.material])m.dispose()
    for(const t of [atlas,micro.normal,micro.map,micro.roughness,browTexture])t.dispose()
    group.removeFromParent()
  }
  setPose(options);setLighting(options)
  return {group,globe,sclera:shell.mesh,setPose,setLighting,getStats,getLidProfile,getOcclusion,dispose}
}
