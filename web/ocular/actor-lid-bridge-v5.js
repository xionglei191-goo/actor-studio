import * as T from 'three'
import {createAnatomy} from './anatomy.js'
import {loadSkinMaps} from './skin-maps.js'
import {loadSkinField} from './skin-field.js'
import {loadPeriocularRelief} from './periocular-relief.js'
import {updateActorOcular} from './actor-bridge.js'

// Canonical face coordinates are metres. All graft calculations below are
// millimetres, nasal to temporal, in the non-rotating anatomical eye socket.
const cutX=20,cutY=15,centerY=2.5
const reg=.86, xBias=-.23
const smooth=(a,b,x)=>{const t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t)}
const radial=(x,y)=>Math.hypot(x/cutX,(y-centerY)/cutY)
const donorX=x=>reg*x+xBias
const donorY=y=>reg*y

// A front ray through the actual master face supplies its detached UV islands
// as well as the three weights of the deforming surface at the physical join.
function faceGrid(skin,center,sign){
  const geometry=skin.geometry, pos=geometry.attributes.position,uv=geometry.attributes.uv,idx=geometry.index
  const grid=new Map(), cell=2
  const serial=(x,y)=>Math.floor(x/cell)+1000*Math.floor(y/cell)
  const rows=[]
  for(let i=0;i<idx.count;i+=3){
    const ids=[idx.getX(i),idx.getX(i+1),idx.getX(i+2)]
    const p=ids.map(id=>[sign*1000*(pos.getX(id)-center[0]),1000*(pos.getY(id)-center[1]),1000*(pos.getZ(id)-center[2])])
    const minX=Math.min(...p.map(q=>q[0])),maxX=Math.max(...p.map(q=>q[0])),minY=Math.min(...p.map(q=>q[1])),maxY=Math.max(...p.map(q=>q[1]))
    if(minX>24||maxX< -24||minY>21||maxY< -16||Math.max(...p.map(q=>q[2]))< -11)continue
    const [a,b,c]=p,den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
    if(Math.abs(den)<1e-6)continue
    const tri={p,ids,den};rows.push(tri)
    for(let y=Math.floor(minY/cell);y<=Math.floor(maxY/cell);y++)for(let x=Math.floor(minX/cell);x<=Math.floor(maxX/cell);x++){
      const key=x+1000*y;if(!grid.has(key))grid.set(key,[]);grid.get(key).push(tri)
    }
  }
  function at(x,y){
    let best=null,front=-Infinity
    for(const t of grid.get(serial(x,y))??[]){
      const [a,b,c]=t.p
      const v=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/t.den
      const w=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/t.den
      const q=1-v-w
      if(Math.min(v,w,q)<-1e-5)continue
      const z=v*a[2]+w*b[2]+q*c[2]
      if(z<=front)continue
      front=z
      const weights=[v,w,q],coord=[0,0]
      for(let j=0;j<3;j++){coord[0]+=uv.getX(t.ids[j])*weights[j];coord[1]+=uv.getY(t.ids[j])*weights[j]}
      best={ids:t.ids,weights,uv:coord,z}
    }
    return best
  }
  return {at,count:rows.length}
}

function trimMaster(skin,eyes){
  const src=skin.geometry,proxy=skin.clone(false),geo=new T.BufferGeometry()
  for(const [k,a] of Object.entries(src.attributes))geo.setAttribute(k,a)
  const canonical=src.attributes.position.clone();geo.setAttribute('actorBind',canonical)
  geo.morphAttributes=src.morphAttributes;geo.morphTargetsRelative=src.morphTargetsRelative
  const tags=new Int8Array(canonical.count),centers=eyes.map(e=>e.old.spec.center)
  for(let i=0;i<tags.length;i++)for(let e=0;e<centers.length;e++){
    const [x,y,z]=centers[e]
    if(canonical.getZ(i)>z-.018&&radial(1000*(canonical.getX(i)-x),1000*(canonical.getY(i)-y))<.995)tags[i]=e+1
  }
  const keep=[],ids=src.index
  for(let i=0;i<ids.count;i+=3){
    const a=ids.getX(i),b=ids.getX(i+1),c=ids.getX(i+2)
    if(tags[a]&&tags[b]===tags[a]&&tags[c]===tags[a])continue
    keep.push(a,b,c)
  }
  geo.setIndex(keep);geo.boundingSphere=src.boundingSphere?.clone()??null;geo.boundingBox=src.boundingBox?.clone()??null
  const mat=skin.material.clone(),prev=mat.onBeforeCompile
  mat.customProgramCacheKey=()=> 'actor-lid-v5-trim-1'
  mat.onBeforeCompile=function(shader,renderer){
    prev.call(this,shader,renderer)
    shader.uniforms.graftCenters={value:centers.map(c=>new T.Vector3().fromArray(c))}
    shader.vertexShader='attribute vec3 actorBind; varying vec3 graftBind;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\ngraftBind=actorBind;')
    shader.fragmentShader='varying vec3 graftBind;uniform vec3 graftCenters[2];\n'+shader.fragmentShader.replace('#include <clipping_planes_fragment>',`#include <clipping_planes_fragment>
      for(int eye=0;eye<2;eye++){
        vec3 local=(graftBind-graftCenters[eye])*1000.;
        if(local.z> -18.&&length(vec2(local.x/${cutX}.,(local.y-${centerY})/${cutY}.))<1.)discard;
      }`)
  }
  proxy.geometry=geo;proxy.material=mat;proxy.morphTargetInfluences=skin.morphTargetInfluences
  proxy.name='Actor face with two fitted ocular apertures';proxy.frustumCulled=false
  skin.parent.add(proxy)
  return {proxy,removed:(ids.count-keep.length)/3,dispose(){
    proxy.removeFromParent()
    // The original graph/skin owns these GPU buffers.
    for(const key of Object.keys(src.attributes))geo.deleteAttribute(key)
    geo.morphAttributes={};geo.dispose();mat.dispose()
  }}
}

function conditionMaterial(source,face){
  const prior=source.onBeforeCompile.bind(source),priorKey=source.customProgramCacheKey()
  const normalMap=face.normalMap,roughMap=face.roughnessMap
  normalMap?.updateMatrix();roughMap?.updateMatrix()
  const surface={pores:{value:normalMap?1:0},match:{value:1}}
  source.userData.graftSurface=surface
  source.customProgramCacheKey=()=>priorKey+'-actor-fit-v5'
  source.onBeforeCompile=(shader,renderer)=>{
    prior(shader,renderer);Object.assign(shader.uniforms,{
      graftFaceMap:{value:face.map},graftFaceNormal:{value:normalMap??face.map},graftFaceRough:{value:roughMap??face.map},
      graftNormalMatrix:{value:normalMap?.matrix??new T.Matrix3()},graftRoughMatrix:{value:roughMap?.matrix??new T.Matrix3()},
      graftNormalScale:{value:face.normalScale??new T.Vector2(1,1)},graftRough:{value:face.roughness},graftHasRough:{value:roughMap?1:0},
      graftMicro:surface.pores,graftMatch:surface.match})
    const vary='varying vec2 fitDomain;varying vec2 fitUV;varying vec2 fitPigment;varying vec3 fitNormal;\n'
    shader.vertexShader='attribute vec2 graftDomain;attribute vec2 faceUV;attribute vec2 cheekUV;attribute vec3 faceNormal;'+vary+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nfitDomain=graftDomain;fitUV=faceUV;fitPigment=cheekUV;fitNormal=normalMatrix*faceNormal;')
    shader.fragmentShader='uniform sampler2D graftFaceMap,graftFaceNormal,graftFaceRough;uniform mat3 graftNormalMatrix,graftRoughMatrix;uniform vec2 graftNormalScale;uniform float graftRough,graftHasRough,graftMicro,graftMatch;'+vary+shader.fragmentShader.replace('#include <alphatest_fragment>',`#include <alphatest_fragment>
      float graftRadius=length(vec2(fitDomain.x/${cutX}.,(fitDomain.y-${centerY})/${cutY}.));
      float graftEdge=smoothstep(.64,.96,graftRadius)*graftMatch;
      if(graftRadius>1.012)discard;
      vec3 actorColour=texture2D(graftFaceMap,fitUV).rgb;
      vec3 mobilePigment=texture2D(graftFaceMap,fitPigment).rgb*mix(vec3(1.),clamp(diffuseColor.rgb/vec3(.51,.28,.215),vec3(.67),vec3(1.27)),.48);
      diffuseColor.rgb=mix(mobilePigment,actorColour,smoothstep(.57,.96,graftRadius));`)
    shader.fragmentShader=shader.fragmentShader.replace('#include <metalnessmap_fragment>',`
      vec2 graftRoughUV=(graftRoughMatrix*vec3(fitUV,1.)).xy;
      roughnessFactor=mix(roughnessFactor,graftRough*mix(1.,texture2D(graftFaceRough,graftRoughUV).g,graftHasRough),graftEdge);
      #include <metalnessmap_fragment>`)
    shader.fragmentShader=shader.fragmentShader.replace('#include <clearcoat_normal_fragment_begin>',`
      vec3 matchingFaceNormal=normalize(fitNormal);
      if(graftMicro<.5)normal=nonPerturbedNormal;
      vec3 matchedNormal=matchingFaceNormal;
      #ifdef USE_NORMALMAP_TANGENTSPACE
        vec2 graftNUV=(graftNormalMatrix*vec3(fitUV,1.)).xy;
        vec3 graftMapN=texture2D(graftFaceNormal,graftNUV).xyz*2.-1.;
        graftMapN.xy*=graftNormalScale;
        mat3 graftBasis=getTangentFrame(-vViewPosition,matchingFaceNormal,graftNUV);
        if(graftMicro>.5)matchedNormal=normalize(graftBasis*graftMapN);
      #endif
      normal=normalize(mix(normal,matchedNormal,graftEdge));
      nonPerturbedNormal=normalize(mix(nonPerturbedNormal,matchingFaceNormal,graftEdge));
      #include <clearcoat_normal_fragment_begin>`)
    shader.fragmentShader=shader.fragmentShader.replace('#include <lights_physical_fragment>',`#include <lights_physical_fragment>
      material.specularColor=mix(material.specularColor,vec3(.04),graftEdge);
      material.specularF90=mix(material.specularF90,1.,graftEdge);
      #ifdef USE_CLEARCOAT
        material.clearcoat*=1.-graftEdge;
      #endif`)
  }
}

function compactSkin(source,grid){
  const sg=source.geometry,ids=sg.index,bind=sg.attributes.position
  const domain=[],border=[]
  for(let v=0;v<bind.count;v++){
    const x=donorX(bind.getX(v)),y=donorY(bind.getY(v))
    domain.push(x,y);border.push(radial(x,y))
  }
  const kept=[],map=new Map(),sourceIds=[],localIndices=[]
  for(let i=0;i<ids.count;i+=3){
    const t=[ids.getX(i),ids.getX(i+1),ids.getX(i+2)]
    if(Math.min(...t.map(v=>border[v]))>1.075)continue
    for(const id of t){
      if(!map.has(id)){map.set(id,sourceIds.length);sourceIds.push(id)}
      localIndices.push(map.get(id))
    }
  }
  const geometry=new T.BufferGeometry();geometry.setIndex(localIndices)
  for(const [name,a] of Object.entries(sg.attributes)){
    const width=a.itemSize,values=new a.array.constructor(sourceIds.length*width)
    for(let i=0;i<sourceIds.length;i++)for(let j=0;j<width;j++)values[i*width+j]=a.array[sourceIds[i]*width+j]
    geometry.setAttribute(name,new T.BufferAttribute(values,width,a.normalized))
  }
  const atUV=[],palette=[],domainOut=[]
  const anchorIds=new Set()
  for(const id of sourceIds){
    const x=domain[id*2],y=domain[id*2+1],radius=border[id],hit=grid.at(x,y)
    const colour=grid.at(.35*x,-11.5)??grid.at(0,-11.5)
    const weight=hit?smooth(.77,.96,radius):0
    const match=radius>.60&&!!hit
    kept.push({hit,weight,match});if(weight||match)for(const k of hit.ids)anchorIds.add(k)
    atUV.push(...(hit?.uv??colour.uv));palette.push(...colour.uv);domainOut.push(x,y)
  }
  geometry.setAttribute('graftDomain',new T.Float32BufferAttribute(domainOut,2))
  geometry.setAttribute('faceUV',new T.Float32BufferAttribute(atUV,2));geometry.setAttribute('cheekUV',new T.Float32BufferAttribute(palette,2))
  const normals=new Float32Array(sourceIds.length*3);for(let j=2;j<normals.length;j+=3)normals[j]=1
  geometry.setAttribute('faceNormal',new T.BufferAttribute(normals,3))
  return {geometry,sourceIds,offers:kept,anchorIds,missedEdge:sourceIds.filter((id,i)=>border[id]>.90&&border[id]<1.03&&!kept[i].hit).length}
}

function orbitalSurface(x,y){
  const r2=x*x+y*y
  return Math.sqrt(Math.max(0,144-r2))
}
function transferDepth(xx,yy,z){
  const rr=xx*xx+yy*yy,sphere=orbitalSurface(xx,yy)
  // Add only actual contact clearance. Subtracting two square-root sphere
  // heights creates a spurious raised circular band around the equator.
  const cap=rr<34?12.97-rr/(7.8*(1+Math.sqrt(Math.max(0,1-.74*rr/60.84)))):0
  return Math.max(z-.17,Math.max(sphere,cap)+.085)
}

function registerOrbitalBed(anatomy,grid){
  // Fit only a low-frequency socket-to-face depth discrepancy. Storing the
  // opened upper-lid crease as a per-vertex offset inverts it into a high
  // ridge when the material stretches out over the closed eye.
  const sources=anatomy.group.children.filter(o=>o.isMesh&&o.geometry.hasAttribute('skinBind'))
  const samples=[]
  for(const y of [-11,-7,7.5,11.5,16])for(const x of [-16,-10,-5,0,5,10,16]){
    const actor=grid.at(x,y);if(!actor)continue
    let z=0,w=0
    for(const src of sources){
      const p=src.geometry.attributes.position
      for(let i=0;i<p.count;i++){
        const dx=donorX(p.getX(i))-x,dy=donorY(p.getY(i))-y
        if(Math.abs(dx)>3.5||Math.abs(dy)>3.5)continue
        const k=Math.exp(-(dx*dx+dy*dy)/3.6);z+=k*transferDepth(x+dx,y+dy,p.getZ(i));w+=k
      }
    }
    if(w>.05)samples.push({x,y,delta:Math.max(-6,Math.min(8,actor.z-z/w))})
  }
  const width=49,height=41,field=new Float32Array(width*height)
  for(let j=0;j<height;j++)for(let i=0;i<width;i++){
    const x=i-24,y=j-18
    let sum=0,w=0
    for(const s of samples){
      const dx=(x-s.x)/5.6,dy=(y-s.y)/4.8,k=Math.exp(-dx*dx-dy*dy)
      sum+=k*s.delta;w+=k
    }
    const horizontal=smooth(7.2,16,Math.abs(x)),vertical=Math.max(smooth(3.2,11.2,y),smooth(4.3,10.5,-y))
    field[j*width+i]=sum/Math.max(.00001,w)*(horizontal+(1-horizontal)*vertical)
  }
  return (x,y)=>{
    const xx=Math.max(0,Math.min(width-1.001,x+24)),yy=Math.max(0,Math.min(height-1.001,y+18))
    const i=xx|0,j=yy|0,u=xx-i,v=yy-j,k=i+j*width
    return (1-v)*((1-u)*field[k]+u*field[k+1])+v*((1-u)*field[k+width]+u*field[k+width+1])
  }
}

function globeEnvelope(eye,sign,rotation=eye.old.rotation){
  const r=rotation.elements
  // Quadratic form of the rotating, non-spherical GLB sclera. The builder
  // fits a 13.25 x 12.50 x 11.55 mm shell and joins a circular limbus.
  const radii=[13.25,12.5,11.55],q=[0,0,0,0,0,0]
  for(let i=0;i<3;i++){
    const a=sign*r[i*4],b=r[i*4+1],c=r[i*4+2],w=1/radii[i]**2
    q[0]+=a*a*w;q[1]+=b*b*w;q[2]+=c*c*w;q[3]+=a*b*w;q[4]+=a*c*w;q[5]+=b*c*w
  }
  const nx=sign*r[8],ny=r[9],nz=r[10],R=7.8*eye.limbus.scale,Q=-.26,lim=5.8*eye.limbus.scale
  const join=eye.limbus.actorDepthMm
  const apex=join+lim*lim/(R*(1+Math.sqrt(1-(1+Q)*(lim/R)**2)))
  const linear=2*R-2*(1+Q)*apex,constant=(1+Q)*apex*apex-2*R*apex,A=1+Q*nz*nz
  return (x,y)=>{
    if(Math.abs(x)>13.6||Math.abs(y)>13.6)return -100
    const halfB=q[4]*x+q[5]*y,C=q[0]*x*x+q[1]*y*y+2*q[3]*x*y-1,disc=halfB*halfB-q[2]*C
    let z=disc<0?-100:(-halfB+Math.sqrt(disc))/q[2]
    const radial=nx*x+ny*y,b=nz*(2*Q*radial+linear),c=x*x+y*y+Q*radial*radial+linear*radial+constant,d=b*b-4*A*c
    if(d>=0){const cap=(-b+Math.sqrt(d))/(2*A);if(radial+nz*cap>=join)z=Math.max(z,cap)}
    return z
  }
}

function buildSocket(owner,eye,skin,skinMaps,sheetFactory){
  const side=eye.old.side.toLowerCase(),sign=side==='left'?1:-1,center=eye.old.spec.center,grid=faceGrid(skin,center,sign)
  const anatomy=createAnatomy(T,{side,seed:104771,skinMaps})
  const sheet=sheetFactory?.(T,anatomy,{deferSourceNormals:true})
  const bed=registerOrbitalBed(anatomy,grid)
  const orbit=new T.Group();orbit.matrixAutoUpdate=false;orbit.name='Fitted lid tissue '+eye.old.side
  const pieces=[],anchors=new Map(),v=new T.Vector3()
  let misses=0,keptTriangles=0
  const usedMaterial=new Set()
  const blinkSlot=skin.morphTargetDictionary['eyeBlink'+eye.old.side]
  for(const original of anatomy.group.children){
    if(!original.isMesh||/brow/i.test(original.name)&&!original.name.startsWith('Upper eyelid'))continue
    const isSkin=original.geometry.hasAttribute('skinBind')
    const source=original.name.startsWith('Upper eyelid')&&sheet?.mesh?sheet.mesh:original
    const crop=isSkin?compactSkin(source,grid):null
    const geometry=crop?.geometry??source.geometry.clone()
    if(crop){
      if(!usedMaterial.has(source.material)){conditionMaterial(source.material,skin.material);usedMaterial.add(source.material)}
      for(const id of crop.anchorIds)if(!anchors.has(id))anchors.set(id,new T.Vector3())
      misses+=crop.missedEdge;keptTriangles+=geometry.index.count/3
    }
    const mesh=new T.Mesh(geometry,source.material)
    mesh.scale.x=sign;mesh.name=original.name+' / fitted '+eye.old.side;mesh.frustumCulled=false
    mesh.castShadow=source.castShadow;mesh.receiveShadow=source.receiveShadow
    orbit.add(mesh);pieces.push({source,mesh,crop,isSkin})
  }
  const oldPieces=['DH_UpperLidSkin_','DH_LacrimalCaruncle_','DH_Lashes_Upper_','DH_Lashes_Lower_','DH_Margin_Upper_','DH_Margin_Lower_']
  const previous=oldPieces.map(name=>owner.getObjectByName(name+eye.old.side)).filter(Boolean).map(mesh=>({mesh,visible:mesh.visible}))
  const canonical=skin.geometry.attributes.position.clone(),rot=new T.Matrix4(),euler=new T.Euler(0,0,0,'YXZ')
  const ids=Uint32Array.from(anchors.keys()),slot=new Map(Array.from(ids,(id,i)=>[id,i]))
  const base=new Float32Array(ids.length*3),residual=new Float32Array(base.length)
  const anchorNormals=new Float32Array(base.length)
  const suppress=new Float32Array(ids.length)
  for(let i=0;i<ids.length;i++){
    const id=ids[i],k=3*i,x=sign*(canonical.getX(id)-center[0])*1000,y=(canonical.getY(id)-center[1])*1000
    base[k]=x;base[k+1]=y;base[k+2]=(canonical.getZ(id)-center[2])*1000
    suppress[i]=1-smooth(.87,.99,radial(x,y))
  }
  for(const piece of pieces){
    piece.frozen=[]
    if(!piece.crop)continue
    const out=[],guide=[],weights=[],nOut=[],nGuide=[],nWeights=[]
    for(let i=0;i<piece.crop.offers.length;i++){
      const {hit,weight,match}=piece.crop.offers[i]
      if(match){nOut.push(i*3);for(let j=0;j<3;j++){nGuide.push(slot.get(hit.ids[j])*3);nWeights.push(hit.weights[j])}}
      if(!weight)continue
      out.push(i*3)
      for(let j=0;j<3;j++){guide.push(slot.get(hit.ids[j])*3);weights.push(hit.weights[j]*weight)}
    }
    piece.links={out:Uint32Array.from(out),guide:Uint32Array.from(guide),weights:Float32Array.from(weights)}
    piece.normalLinks={out:Uint32Array.from(nOut),guide:Uint32Array.from(nGuide),weights:Float32Array.from(nWeights)}
  }
  function sampleAnchors(neutral){
    const current=skin.geometry.attributes.position
    const morphs=skin.geometry.morphAttributes.position,weights=skin.morphTargetInfluences
    const normals=skin.geometry.attributes.normal,normMorphs=skin.geometry.morphAttributes.normal
    for(let i=0;i<ids.length;i++){
      const id=ids[i],k=i*3
      residual[k]=neutral?0:sign*(current.getX(id)-canonical.getX(id))*1000
      residual[k+1]=neutral?0:(current.getY(id)-canonical.getY(id))*1000
      residual[k+2]=neutral?0:(current.getZ(id)-canonical.getZ(id))*1000
      if(!neutral){anchorNormals[k]=sign*normals.getX(id);anchorNormals[k+1]=normals.getY(id);anchorNormals[k+2]=normals.getZ(id)}
    }
    if(!neutral)for(let j=0;j<morphs.length;j++){
      const weight=weights[j];if(!weight)continue
      const d=morphs[j]
      for(let i=0;i<ids.length;i++){
        const id=ids[i],k=i*3,w=1000*weight*(j===blinkSlot?1-suppress[i]:1)
        residual[k]+=sign*w*d.getX(id);residual[k+1]+=w*d.getY(id);residual[k+2]+=w*d.getZ(id)
        if(normMorphs?.[j]){
          const n=normMorphs[j],nw=weight*(j===blinkSlot?1-suppress[i]:1)
          anchorNormals[k]+=sign*nw*n.getX(id);anchorNormals[k+1]+=nw*n.getY(id);anchorNormals[k+2]+=nw*n.getZ(id)
        }
      }
    }
  }
  let last='',updates=0,milliseconds=0,slowest=0,sourceTime=0,joinError=0,bankBytes=0
  function exact(b,y,p,neutral=false){
      const started=performance.now(),front=globeEnvelope(eye,sign,rot.makeRotationFromEuler(euler.set(-p,y,0,'YXZ')))
      anatomy.setPose({blink:b,gazeYaw:y,gazePitch:p});sheet?.update({blink:b,gazeYaw:y,gazePitch:p})
      if(!neutral)sourceTime+=performance.now()-started
      sampleAnchors(neutral)
      for(let i=0;i<ids.length;i++){const k=3*i;anchors.get(ids[i]).set(base[k]+residual[k],base[k+1]+residual[k+1],base[k+2]+residual[k+2])}
      for(const {source,mesh,crop,isSkin} of pieces){
        const original=source.geometry.attributes.position,g=mesh.geometry,pos=g.attributes.position
        const marginSign=source.name==='Upper palpebral margin'?-1:source.name==='Lower palpebral margin'?1:0
        for(let i=0;i<pos.count;i++){
          const j=crop?crop.sourceIds[i]:i
          const x=donorX(original.getX(j)),yy=donorY(original.getY(j)),z=transferDepth(x,yy,original.getZ(j))
          v.set(x,yy,z+bed(x,yy))
          // The apposed posterior edges can overlap slightly in contact.
          // Keep the outer (skin-side) rim fixed to its adjacent tissue.
          if(marginSign&&b>.93)v.y+=marginSign*.07*smooth(.93,1,b)*smooth(9,11.8,Math.abs(x))*(1-g.attributes.uv.getY(i))**2
          if(crop?.offers[i].weight){
            const {hit,weight}=crop.offers[i];v.multiplyScalar(1-weight)
            for(let c=0;c<3;c++)v.addScaledVector(anchors.get(hit.ids[c]),weight*hit.weights[c])
            v.z+=.012*weight
          }
          // Registration of the orbital bed can lower a lateral point again.
          // Apply the clearance after every warp, including the animated seam.
          const surface=front(v.x,v.y)+(isSkin?.21:.14)
          const delta=Math.max(0,.18-Math.abs(surface-v.z))
          const finalZ=Math.max(surface,v.z)+delta*delta/(4*.18)
          if(crop?.offers[i].weight===1)joinError=Math.max(joinError,Math.abs(finalZ-v.z+.012))
          v.z=finalZ
          pos.setXYZ(i,v.x,v.y,v.z)
        }
        pos.needsUpdate=true
        if(isSkin)g.computeVertexNormals()
        else if(g.attributes.normal&&source.geometry.attributes.normal){g.attributes.normal.copyArray(source.geometry.attributes.normal.array);g.attributes.normal.needsUpdate=true}
        if(!isSkin&&g.attributes.tangent&&source.geometry.attributes.tangent){
          g.attributes.tangent.copyArray(source.geometry.attributes.tangent.array);g.attributes.tangent.needsUpdate=true
        }
      }
  }
  const blinkKnots=[0,.13,.28,.43,.55,.66,.76,.86,.94,1],pitchKnots=[-.58,-.28,0,.28,.58]
  const pack=(array,scale)=>{const a=new Int16Array(array.length);for(let i=0;i<a.length;i++)a[i]=Math.max(-32767,Math.min(32767,Math.round(array[i]*scale)));return a}
  const bankStart=performance.now()
  for(const p of pitchKnots)for(const b of blinkKnots){
    exact(b,0,p,true)
    for(const piece of pieces){
      const a=piece.mesh.geometry.attributes
      const frame={pos:pack(a.position.array,512),norm:pack(a.normal.array,32767),tangent:a.tangent?pack(a.tangent.array,32767):null}
      piece.frozen.push(frame);bankBytes+=frame.pos.byteLength+frame.norm.byteLength+(frame.tangent?.byteLength??0)
    }
  }
  const prepareMs=performance.now()-bankStart
  for(const piece of pieces){
    // The projected support of the rotating shell is compact. Cache a
    // conservative union over every blink/pitch sample and check this subset
    // on every interpolated pose, including straight gaze at grid midpoints.
    const count=piece.mesh.geometry.attributes.position.count,inside=new Uint8Array(count)
    for(const f of piece.frozen)for(let i=0;i<count;i++){
      const k=3*i
      if(f.pos[k]**2+f.pos[k+1]**2<214*512**2&&f.pos[k+2]<17.8*512)inside[i]=1
    }
    piece.support=Uint32Array.from(inside.reduce((a,v,i)=>{if(v)a.push(3*i);return a},[]))
  }
  function bracket(v,knots){
    let i=0;while(i<knots.length-2&&v>knots[i+1])i++
    return [i,Math.max(0,Math.min(1,(v-knots[i])/(knots[i+1]-knots[i])))]
  }
  function blend(dst,a,b,c,d,wa,wb,wc,wd){
    for(let k=0;k<dst.length;k++)dst[k]=wa*a[k]+wb*b[k]+wc*c[k]+wd*d[k]
  }
  function cached(b,y,p){
    const [u,fb]=bracket(b,blinkKnots),[v,fp]=bracket(p,pitchKnots),n=blinkKnots.length
    const wa=(1-fb)*(1-fp),wb=fb*(1-fp),wc=(1-fb)*fp,wd=fb*fp
    const front=globeEnvelope(eye,sign,rot.makeRotationFromEuler(euler.set(-p,y,0,'YXZ')))
    sampleAnchors(false)
    for(const piece of pieces){
      const attr=piece.mesh.geometry.attributes,frames=piece.frozen,idx=v*n+u,a=frames[idx],b=frames[idx+1],c=frames[idx+n],d=frames[idx+n+1]
      const pos=attr.position.array
      blend(pos,a.pos,b.pos,c.pos,d.pos,wa/512,wb/512,wc/512,wd/512)
      blend(attr.normal.array,a.norm,b.norm,c.norm,d.norm,wa/32767,wb/32767,wc/32767,wd/32767)
      if(attr.tangent){blend(attr.tangent.array,a.tangent,b.tangent,c.tangent,d.tangent,wa/32767,wb/32767,wc/32767,wd/32767);attr.tangent.needsUpdate=true}
      if(piece.links){
        const {out,guide,weights}=piece.links
        for(let i=0;i<out.length;i++){
          const k=out[i],j=3*i,aa=guide[j],bb=guide[j+1],cc=guide[j+2],wa=weights[j],wb=weights[j+1],wc=weights[j+2]
          for(let ch=0;ch<3;ch++)pos[k+ch]+=wa*residual[aa+ch]+wb*residual[bb+ch]+wc*residual[cc+ch]
        }
      }
      for(const k of piece.support){
        const x=pos[k],y=pos[k+1]
        if(x*x+y*y<160){const z=front(x,y)+(piece.isSkin?.21:.14);if(pos[k+2]<z)pos[k+2]=z}
      }
      attr.position.needsUpdate=true;attr.normal.needsUpdate=true
    }
  }
  const upper=pieces.find(p=>p.source.name==='Upper palpebral margin').mesh.geometry.attributes.position
  const lower=pieces.find(p=>p.source.name==='Lower palpebral margin').mesh.geometry.attributes.position
  const high=Array.from({length:47},()=>[0,0]),low=Array.from({length:47},()=>[0,0])
  let plane=12.3
  const originalAnchors=new Float32Array(ids.length*6)
  let lastPositionVersion=-1,lastNormalVersion=-1,anchorRevision=0
  function refreshMaster(){
    const pos=skin.geometry.attributes.position,norm=skin.geometry.attributes.normal
    if(lastPositionVersion===pos.version&&lastNormalVersion===norm.version)return
    let changed=false
    for(let i=0;i<ids.length;i++){
      const id=ids[i],k=6*i
      const x=pos.getX(id),y=pos.getY(id),z=pos.getZ(id),nx=norm.getX(id),ny=norm.getY(id),nz=norm.getZ(id)
      if(x===originalAnchors[k]&&y===originalAnchors[k+1]&&z===originalAnchors[k+2]&&nx===originalAnchors[k+3]&&ny===originalAnchors[k+4]&&nz===originalAnchors[k+5])continue
      originalAnchors[k]=x;originalAnchors[k+1]=y;originalAnchors[k+2]=z;originalAnchors[k+3]=nx;originalAnchors[k+4]=ny;originalAnchors[k+5]=nz;changed=true
    }
    lastPositionVersion=pos.version;lastNormalVersion=norm.version;if(changed)anchorRevision++
  }
  function update(blink,yaw,pitch,controls,mode){
    refreshMaster()
    const b=Math.min(1,Math.max(0,blink)),y=yaw,p=pitch,key=[b,y,p,controls,mode,anchorRevision].join(',')
    if(key!==last){
      const started=performance.now()
      if(mode==='exact')exact(b,y,p);else cached(b,y,p)
      for(const piece of pieces){
        if(!piece.normalLinks)continue
        const attr=piece.mesh.geometry.attributes.faceNormal,{out,guide,weights}=piece.normalLinks
        for(let i=0;i<out.length;i++){
          const k=out[i],j=3*i,aa=guide[j],bb=guide[j+1],cc=guide[j+2],wa=weights[j],wb=weights[j+1],wc=weights[j+2]
          for(let ch=0;ch<3;ch++)attr.array[k+ch]=wa*anchorNormals[aa+ch]+wb*anchorNormals[bb+ch]+wc*anchorNormals[cc+ch]
        }
        attr.needsUpdate=true
      }
      const rotation=eye.old.rotation.elements,scale=eye.limbus.scale,offset=eye.limbus.offset
      let z=0,total=0
      for(let i=0;i<47;i++){
        const j=Math.round((sign>0?i:46-i)*172/46)
        for(const [src,out] of [[upper,high[i]],[lower,low[i]]]){
          out[0]=(sign*src.getX(j)-rotation[8]*offset)/scale;out[1]=(src.getY(j)-rotation[9]*offset)/scale
          const w=Math.max(0,1-(out[0]/5.8)**2);z+=w*(src.getZ(j)-rotation[10]*offset)/scale;total+=w
        }
      }
      if(total)plane=z/total
      last=key;const elapsed=performance.now()-started;updates++;milliseconds+=elapsed;slowest=Math.max(slowest,elapsed)
    }
    eye.optical.setOcclusion({upperLid:high,lowerLid:low,profilesArePosed:true,blink:b,gazeYaw:y,gazePitch:p,lidZ:plane})
  }
  return {orbit,pieces,previous,update,stats:()=>({side,apertureWidthMm:28.15*reg,anchors:anchors.size,verticesWithoutMasterAtSeam:misses,donorTriangles:keptTriangles,bankedTriangles:grid.count,replaced:previous.map(p=>p.mesh.name),changedPoses:updates,anchorRevision,meanChangedMs:milliseconds/Math.max(1,updates),meanSourceMs:sourceTime/Math.max(1,updates),maxChangedMs:slowest,maximumAnchorOffsetMm:joinError,cacheBytes:bankBytes,cacheBuildMs:prepareMs}),
    invalidate(){last=''},dispose(){for(const piece of pieces){piece.frozen.length=0;piece.mesh.geometry.dispose()}orbit.removeFromParent();sheet?.dispose();anatomy.dispose()}}
}

/** Private prototype. Attach after bindDetailGraph, update after updateActorOcular.
 * Source GLB topology and graph buffers remain live behind a trimmed render copy. */
export async function attachActorLidBridgeV5(owner,system,{sheetFactory,skinMaps:providedMaps,enabled:initial=false,solver='cached'}={}){
  if(!['cached','exact'].includes(solver))throw Error('Unknown eyelid solver')
  const skin=owner.getObjectByName('DH_Skin')
  if(!skin?.isSkinnedMesh||system?.eyes.length!==2)throw Error('Expected detailed bilateral skinned actor')
  const maps=providedMaps??await Promise.all([loadSkinMaps(T),loadSkinField(T),loadPeriocularRelief(T)]).then(([base,identityField,periocular])=>Object.assign(base,{identityField,periocular}))
  const sockets=system.eyes.map(e=>buildSocket(owner,e,skin,maps,sheetFactory)),trim=trimMaster(skin,system.eyes)
  const inverse=new T.Matrix4(),mm=new T.Matrix4().makeScale(.001,.001,.001)
  for(const s of sockets)owner.add(s.orbit)
  const materials=new Map()
  for(const s of sockets)for(const {mesh} of s.pieces)if(!materials.has(mesh.material))materials.set(mesh.material,{normal:mesh.material.normalMap,bump:mesh.material.bumpMap})
  let enabled=false,displayed=null,pores=null,wireframe=null,disposed=false
  const skinVisible=skin.visible
  function syncAppearance(){
    const source=skin.material,proxy=trim.proxy.material,micro=!!source.normalMap,wire=!!source.wireframe
    if(micro===pores&&wire===wireframe&&source.normalMap===proxy.normalMap&&source.bumpMap===proxy.bumpMap)return
    pores=micro;wireframe=wire;proxy.normalMap=source.normalMap;proxy.bumpMap=source.bumpMap
    proxy.displacementScale=source.displacementScale;proxy.wireframe=wire;proxy.needsUpdate=true
    for(const [m,original] of materials){
      m.wireframe=wire
      if(m.userData.graftSurface){
        m.normalMap=micro?original.normal:null;m.bumpMap=micro?original.bump:null
        m.userData.graftSurface.pores.value=micro?1:0
      }
      m.needsUpdate=true
    }
  }
  function reconcile(){
    const next=enabled&&system.enabled&&system.eyes.every(e=>e.old.enabled!==false&&e.old.mesh.material===e.old.material)
    if(displayed!==next){
      const was=displayed;displayed=next
      skin.visible=next?false:skinVisible;trim.proxy.visible=next
      for(const s of sockets){
        s.orbit.visible=next;s.invalidate()
        for(const o of s.previous)o.mesh.visible=next?false:o.visible
      }
      // Restore the original moving eyelid optical uniforms immediately,
      // even for a paused camera between two poses.
      if(was&&!next)updateActorOcular(system)
    }else if(displayed)for(const s of sockets)for(const o of s.previous)o.mesh.visible=false
    syncAppearance()
  }
  function setEnabled(value){
    if(disposed)return
    enabled=!!value;reconcile()
  }
  function update(){
    if(disposed)return
    reconcile();if(!displayed)return
    owner.updateMatrixWorld(true);inverse.copy(owner.matrixWorld).invert()
    const controls=skin.morphTargetInfluences.map(x=>Math.round(x*500)).join('.')
    for(let i=0;i<sockets.length;i++){
      const s=sockets[i],e=system.eyes[i];s.orbit.matrix.copy(inverse).multiply(e.local).multiply(mm);s.orbit.matrixWorldNeedsUpdate=true
      s.update(e.old.uniforms.eyeBlink.value,e.old.euler.y,-e.old.euler.x,controls,solver)
    }
  }
  setEnabled(initial)
  return {setEnabled,update,syncAppearance,setSolver(value){if(!['cached','exact'].includes(value))throw Error('Unknown eyelid solver');solver=value;for(const s of sockets)s.invalidate()},getStats:()=>({enabled,displayed,solver,pores,wireframe,removedOriginalTriangles:trim.removed,eyes:sockets.map(x=>x.stats())}),
    dispose(){if(disposed)return;setEnabled(false);disposed=true;trim.dispose();for(const s of sockets)s.dispose();materials.clear();if(!providedMaps){for(const tex of [maps.pigment,maps.relief,maps.identityField.texture,maps.periocular.texture])tex?.dispose()}}}
}
