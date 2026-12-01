// Millimetres. X runs from the nasal to the temporal canthus, Z points forward.
// Population trends follow Kerbiriou et al., CGF 2024, doi:10.1111/cgf.15040.
// Individual follicle positions, curves, colours and diameters are seeded priors.
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x))
const mix=(a,b,t)=>a+(b-a)*t
const smooth=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)}
const sq=x=>x*x
const tau=2*Math.PI
const linear=x=>(x/=255)<=.04045?x/12.92:((x+.055)/1.055)**2.4

function randomSource(seed){
  let state=seed>>>0
  return ()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296}
}

function hairMaterial(T){
  const material=new T.MeshPhysicalMaterial({vertexColors:true,metalness:0,ior:1.55,
    roughness:.48,specularIntensity:.45,anisotropy:.54})
  material.name='Keratin shafts'
  material.customProgramCacheKey=()=>'ocular-hair-tangent-v4'
  material.onBeforeCompile=shader=>{
    shader.vertexShader='attribute float strandRoughness; varying float fiberRoughness;\n'+shader.vertexShader
    shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nfiberRoughness=strandRoughness;')
    shader.fragmentShader='varying float fiberRoughness;\n'+shader.fragmentShader
    shader.fragmentShader=shader.fragmentShader.replace('#include <roughnessmap_fragment>',
      '#include <roughnessmap_fragment>\nroughnessFactor=clamp(roughnessFactor+fiberRoughness,.36,.65);')
    // A narrow, dark fibre receives light around its circumference. Mixing the
    // circumferential mean with the resolved surface term avoids a solid black
    // far flank. Shadows and the longitudinal specular lobe stay directional.
    const lambert='reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );'
    const lighting=T.ShaderChunk.lights_physical_pars_fragment
    if(!lighting.includes(lambert))throw Error('Unsupported physical lighting chunk for ocular hair')
    shader.fragmentShader=shader.fragmentShader.replace('#include <lights_physical_pars_fragment>',
      lighting.replace(lambert,`float axial = dot(normalize(vTangent),directLight.direction);
      float meanAcross = sqrt(max(0.,1.-axial*axial))*.31830989;
      reflectedLight.directDiffuse += directLight.color * mix(dotNL,meanAcross,.39) * BRDF_Lambert(material.diffuseColor);`))
  }
  return material
}

// The integral gives denser central lower lashes without placing a bundle about
// a repeated "leader". Independent staggered rows have different renewal intervals.
function rowPositions(random,count,density){
  const cumulative=[0],steps=96
  for(let i=0;i<steps;i++)cumulative.push(cumulative[i]+density((i+.5)/steps))
  const gaps=Array.from({length:count+1},()=>.22+.90*random()+.54*random())
  const total=gaps.reduce((sum,x)=>sum+x,0)
  let distance=0,cell=0
  return gaps.slice(0,count).map(gap=>{
    distance+=gap
    const goal=distance/total*cumulative[steps]
    while(cell<steps-1&&goal>cumulative[cell+1])cell++
    return (cell+(goal-cumulative[cell])/(cumulative[cell+1]-cumulative[cell]))/steps
  })
}

function lashPopulation(upper,seed){
  const random=randomSource(seed),strands=[]
  const rowCounts=upper?[47,43,34,19]:[28,21,12]
  const density=u=>upper?.50+.63*Math.exp(-sq((u-.57)/.40)):
    .14+1.08*Math.exp(-sq((u-.52)/.33))
  for(let row=0;row<rowCounts.length;row++){
    for(const u of rowPositions(random,rowCounts[row],density)){
      const x=mix(upper?-12.05:-11.45,13.25,u)
      const young=random()<(row===rowCounts.length-1?.63:.16+.10*random())
      const body=upper?Math.exp(-sq((u-.66)/.47)):Math.exp(-sq((u-.51)/.36))
      const grown=(upper?2.9+3.4*body:1.85+2.05*body)*(.80+.35*random())
      const maturity=random()
      const matureScale=upper?.76+.24*smooth(.3,.85,maturity):.86+.14*maturity
      const length=grown*(young?.30+.42*random():matureScale)
      const radius=(upper?.031+.018*random():.019+.012*random())*(young?.45+.29*random():.84+.16*maturity)
      const lateral=smooth(.52,.98,u),noise=random()+random()-1
      const rootLift=upper?.16+.07*Math.sin(Math.PI*u)-.090*lateral:-.055-.075*body
      const theta=rootLift+noise*(upper?.24:.30)
      const bend=(upper?1:-1)*(upper?(.17+.43*random()):(.23+.50*random()))*(young?.70:1)
      const yaw=(upper?mix(-.26,.43,u):mix(-.18,.28,u))+.10*Math.sin(10*u+.55)+.25*(random()+random()-1)
      const pine=.55*random()+.45*random()
      const color=(upper?39:65)+pine*(young?45:38)+(young?9:0)
      strands.push({upper,x,u,length,radius,offset:.57+.38*row/(rowCounts.length-1)+.060*(random()-.5),
        theta,bend,yaw,sideBend:(random()+random()-1)*.23+(.04+.08*lateral),
        bendPower:.73+.72*random(),axisRatio:.76+.20*random(),roll:(random()-.5)*1.7,
        taper:.23+.25*random(),emergence:.72+.22*random(),rotation:.91+.15*random(),
        roughness:-.062+.105*random(),color:[color,color*.76+1,color*.64+2],
        tipLift:(young?19:14)+11*random()})
    }
  }
  return strands
}

// Visible distribution from the two brows in reference/model.png, reflected
// nasal-to-temporal and aligned to the local brow ridge. Values summarise
// broad pigment/shape at photo resolution; individual hairs are synthesized.
const browBody=[.04,.31,.73,.91,1,.96,.83,.69,.62,.63,.57,.43,.07]
const browRidge=[11.25,11.78,12.47,13.04,13.40,13.47,13.57,13.82,14.17,14.08,13.74,13.10,12.12]
function profile(values,u){
  const k=clamp(u,0,1)*(values.length-1),i=Math.min(values.length-2,Math.floor(k))
  return mix(values[i],values[i+1],k-i)
}
function browPopulation(seed){
  const random=randomSource(seed),strands=[]
  // The medial head is feathered, different directions converge in the body,
  // and the tail becomes a shallow, narrower band along the brow ridge.
  for(const u of rowPositions(random,451,x=>profile(browBody,x))){
    const x=mix(-13.55,18.2,u),fine=random()<.42+.19*(1-smooth(.03,.24,u))
    const across=clamp((random()+random()+random()-1.5)/1.08,-1.13,1.13)
    const halfWidth=(1.2+1.42*Math.sin(Math.PI*u)**.68)*(1-.58*smooth(.67,.99,u))
    const arch=profile(browRidge,u)
    const y=arch+across*halfWidth
    const head=1-smooth(.03,.36,u),tail=smooth(.65,.97,u)
    const angle=mix(.53-.28*across-.56*tail,.99-.16*across,head)
      +.20*(random()+random()-1)+.055*Math.sin(12*u+across)
    const length=(1.86+2.0*random())*(1-.24*head-.16*tail)*(fine?.40+.34*random():1)
    const color=61+35*(.5*random()+.5*random())+(fine?15:0)+10*head
    strands.push({x,y,u,length,radius:(.026+.018*random())*(fine?.46+.27*random():1),
      angle,turn:(random()+random()-1)*.23-.22*head-.13+.09*across,lift:(fine?.055:.11)+random()*.11,
      restTip:.025+.09*random(),axisRatio:.62+.29*random(),roll:(random()-.5)*1.5,
      taper:.34+.27*random(),emergence:.65+.22*random(),roughness:-.032+.109*random(),
      color:[color,color*.80+2,color*.68+3],tipLift:8+random()*12})
  }
  return strands
}

// A low-frequency basal density map comes from the same 3-D follicles. Long
// strokes are rendered once, by their shafts, even where many brow hairs overlap.
function browDensity(T,strands){
  const w=512,h=164,fx=w/37.6,fy=h/12,field=new Float32Array(w*h)
  for(const s of strands){
    const dx=Math.cos(s.angle),dy=Math.sin(s.angle),length=.64+.29*s.length,width=.42+3.4*s.radius
    const cx=(s.x+.31*length*dx+14.6)*fx,cy=(s.y+.31*length*dy-7.2)*fy
    const reach=Math.ceil(2*Math.max(length*fx,width*fy))
    for(let y=Math.max(0,Math.floor(cy-reach));y<=Math.min(h-1,Math.ceil(cy+reach));y++){
      for(let x=Math.max(0,Math.floor(cx-reach));x<=Math.min(w-1,Math.ceil(cx+reach));x++){
        const rx=(x+.5-cx)/fx,ry=(y+.5-cy)/fy
        const d=sq((rx*dx+ry*dy)/length)+sq((-rx*dy+ry*dx)/width)
        if(d<4)field[y*w+x]+=(.12+2.25*s.radius)*Math.exp(-1.4*d)
      }
    }
  }
  const data=Uint8Array.from(field,v=>Math.round(255*.68*(1-Math.exp(-v))))
  const map=new T.DataTexture(data,w,h,T.RedFormat)
  map.name='Basal density of the posed brow follicles'
  map.minFilter=T.LinearMipmapLinearFilter;map.magFilter=T.LinearFilter;map.generateMipmaps=true;map.needsUpdate=true
  return map
}

function sampleLash(s,steps){
  const p=new Float32Array((steps+1)*3)
  const increment=s.length/steps
  for(let j=1;j<=steps;j++){
    const t=(j-.5)/steps,theta=s.theta+s.bend*t**s.bendPower,yaw=s.yaw+s.sideBend*t*(.4+.6*t)
    const yz=Math.cos(theta),k=3*j
    p[k]=p[k-3]+increment*yz*Math.sin(yaw)
    p[k+1]=p[k-2]+increment*Math.sin(theta)
    p[k+2]=p[k-1]+increment*yz*Math.cos(yaw)
  }
  // Store the neutral head-space curve relative to its own follicle frame.
  // At rest the rim's slope is already present in the attachment and must
  // not be added to a lateral fan a second time.
  const f=s.restFrame
  for(let k=0;k<p.length;k+=3){
    const x=p[k],y=p[k+1],z=p[k+2]
    p[k]=f[0]*x+f[1]*y+f[2]*z;p[k+1]=f[3]*x+f[4]*y+f[5]*z;p[k+2]=f[6]*x+f[7]*y+f[8]*z
  }
  return p
}

function sampleBrow(s,steps,surface){
  const p=new Float32Array((steps+1)*3),tmp=[0,0,0]
  let x=s.x,y=s.y
  for(let j=0;j<=steps;j++){
    const t=j/steps
    if(j){const angle=s.angle+s.turn*(j-.5)/steps
      x+=Math.cos(angle)*s.length/steps;y+=Math.sin(angle)*s.length/steps}
    surface(x,y,tmp)
    p[3*j]=tmp[0];p[3*j+1]=tmp[1]
    p[3*j+2]=tmp[2]-.018*(1-t)+s.lift*Math.sin(Math.PI*t)+s.restTip*t
  }
  return p
}

// Mesh storage is strand -> ring -> polygon side. The optics pass recovers
// centerlines and radii from these posed vertices to project the actual lashes.
function sweep(T,strands,material,name,steps,sides,sample,move){
  const stride=(steps+1)*sides,count=stride*strands.length
  const positions=new Float32Array(3*count),normals=new Float32Array(3*count),tangents=new Float32Array(4*count)
  const colors=new Float32Array(3*count),roughness=new Float32Array(count),indices=[]
  const geom=new T.BufferGeometry()
  for(let i=0;i<strands.length;i++){
    const s=strands[i],axis=sample(s,steps)
    let rx=1,ry=0,rz=0
    for(let j=0;j<=steps;j++){
      const t=j/steps,lo=3*Math.max(0,j-1),hi=3*Math.min(steps,j+1)
      let tx=axis[hi]-axis[lo],ty=axis[hi+1]-axis[lo+1],tz=axis[hi+2]-axis[lo+2]
      const inv=1/Math.hypot(tx,ty,tz);tx*=inv;ty*=inv;tz*=inv
      // Carry the cross-section frame along the curve without rolling
      // abruptly when the tangent crosses a coordinate-axis threshold.
      if(j===0&&Math.abs(tx)>.8){rx=0;rz=1}
      const dot=rx*tx+ry*ty+rz*tz
      let ax=rx-dot*tx,ay=ry-dot*ty,az=rz-dot*tz
      const ai=1/Math.hypot(ax,ay,az);ax*=ai;ay*=ai;az*=ai
      rx=ax;ry=ay;rz=az
      const bx=ty*az-tz*ay,by=tz*ax-tx*az,bz=tx*ay-ty*ax
      const thickness=s.radius*mix(s.emergence,1,smooth(0,.15,t))*
        ((1-.33*t)*(1-.978*smooth(s.taper,1,t)))
      const litTip=s.tipLift*(.13*t+.87*smooth(.50,1,t))
      for(let k=0;k<sides;k++){
        const v=i*stride+j*sides+k,angle=tau*k/sides+s.roll
        const ca=Math.cos(angle),sa=Math.sin(angle),offset=3*v
        positions[offset]=axis[3*j]+(ax*ca+bx*sa*s.axisRatio)*thickness
        positions[offset+1]=axis[3*j+1]+(ay*ca+by*sa*s.axisRatio)*thickness
        positions[offset+2]=axis[3*j+2]+(az*ca+bz*sa*s.axisRatio)*thickness
        let nx=ax*ca+bx*sa/s.axisRatio,ny=ay*ca+by*sa/s.axisRatio,nz=az*ca+bz*sa/s.axisRatio
        const ni=1/Math.hypot(nx,ny,nz);nx*=ni;ny*=ni;nz*=ni
        normals.set([nx,ny,nz],offset);tangents.set([tx,ty,tz,1],4*v)
        colors[offset]=linear(s.color[0]+litTip)
        colors[offset+1]=linear(s.color[1]+.84*litTip)
        colors[offset+2]=linear(s.color[2]+.69*litTip)
        roughness[v]=s.roughness+.065*t*t
        if(j<steps){const next=i*stride+j*sides+(k+1)%sides
          indices.push(v,next,v+sides,next,next+sides,v+sides)}
      }
    }
  }
  const attr=(a,n)=>new T.BufferAttribute(a,n).setUsage(move?T.DynamicDrawUsage:T.StaticDrawUsage)
  geom.setAttribute('position',attr(positions,3));geom.setAttribute('normal',attr(normals,3));geom.setAttribute('tangent',attr(tangents,4))
  geom.setAttribute('color',new T.BufferAttribute(colors,3));geom.setAttribute('strandRoughness',new T.BufferAttribute(roughness,1))
  geom.setIndex(indices);geom.userData.strands={segments:steps,sides,count:strands.length}
  const mesh=new T.Mesh(geom,material);mesh.name=name
  if(!move)return {mesh,count:strands.length,update(){}}
  const restP=positions.slice(),restN=normals.slice(),restT=tangents.slice()
  const transform=new Float64Array(12)
  function update(blink,pitch,contact){
    for(let i=0;i<strands.length;i++){
      move(strands[i],blink,pitch,contact,transform)
      const [ax,ay,az,bx,by,bz,cx,cy,cz,ox,oy,oz]=transform
      const stop=(i+1)*stride
      for(let v=i*stride;v<stop;v++){
        const k=v*3,t=v*4
        const x=restP[k],y=restP[k+1],z=restP[k+2]
        positions[k]=ox+ax*x+bx*y+cx*z;positions[k+1]=oy+ay*x+by*y+cy*z;positions[k+2]=oz+az*x+bz*y+cz*z
        const nx=restN[k],ny=restN[k+1],nz=restN[k+2]
        normals[k]=ax*nx+bx*ny+cx*nz;normals[k+1]=ay*nx+by*ny+cy*nz;normals[k+2]=az*nx+bz*ny+cz*nz
        const tx=restT[t],ty=restT[t+1],tz=restT[t+2]
        tangents[t]=ax*tx+bx*ty+cx*tz;tangents[t+1]=ay*tx+by*ty+cy*tz;tangents[t+2]=az*tx+bz*ty+cz*tz
      }
    }
    for(const key of ['position','normal','tangent'])geom.attributes[key].needsUpdate=true
  }
  return {mesh,count:strands.length,follicles:strands,update}
}

export function createOcularHair(T,{seed=104771,side='left',contour,marginSection,tissue}){
  const localSeed=(seed^(side==='right'?0x59463c91:0))>>>0
  const material=hairMaterial(T),root=[0,0,0],left=[0,0,0],right=[0,0,0]
  function margin(x,s,blink,pitch,out){
    return marginSection(x,s.upper,contour(x,blink,pitch),s.offset,out,blink)
  }
  function follow(s,blink,pitch,contact,m){
    margin(s.x,s,blink,pitch,root);margin(s.x-.075,s,blink,pitch,left);margin(s.x+.075,s,blink,pitch,right)
    const z=contact?contact.fit(root[0],root[1],root[2]-.04,.078):root[2]-.04
    let ax=right[0]-left[0],ay=right[1]-left[1],az=right[2]-left[2]
    const inv=1/Math.hypot(ax,ay,az);ax*=inv;ay*=inv;az*=inv
    const planar=Math.hypot(ax,ay),ux=-ay/planar,uy=ax/planar
    const fx=-az*uy,fy=az*ux,fz=planar
    const radial=Math.atan2(root[1],root[2])-s.restElevation
    const hinge=(s.upper?-.34-.27*(1-blink):.065)*blink*(.72+.28*Math.sin(Math.PI*s.u))
    const roll=(radial+hinge)*s.rotation,co=Math.cos(roll),si=Math.sin(roll)
    m[0]=ax;m[1]=ay;m[2]=az
    m[3]=ux*co-fx*si;m[4]=uy*co-fy*si;m[5]=-fz*si
    m[6]=fx*co+ux*si;m[7]=fy*co+uy*si;m[8]=fz*co
    m[9]=root[0];m[10]=root[1];m[11]=z
  }
  function lashes(upper,subseed){
    const strands=lashPopulation(upper,subseed)
    for(const s of strands){
      margin(s.x,s,0,0,root);s.restElevation=Math.atan2(root[1],root[2])
      s.restFrame=new Float64Array(12);follow(s,0,0,null,s.restFrame)
    }
    const name=upper?'Upper cilia, staggered follicles':'Lower cilia, staggered follicles'
    const piece=sweep(T,strands,material,name,9,6,sampleLash,follow)
    piece.update(0,0,null)
    return piece
  }
  const browStrands=browPopulation(localSeed+87)
  function browSurface(x,y,out){
    marginSection(x,true,contour(x,0,0),1,left,0)
    tissue(x,Math.max(.1,y-left[1]),true,0,0,out)
  }
  const brow=sweep(T,browStrands,material,'Eyebrow guard hairs',6,6,(s,steps)=>sampleBrow(s,steps,browSurface))
  return {material,upper:lashes(true,localSeed+37),lower:lashes(false,localSeed+73),brow,browTexture:browDensity(T,browStrands)}
}
