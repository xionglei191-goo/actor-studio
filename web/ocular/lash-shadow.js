// Four receiving planes in one small atlas. Each deposits the posed hair shafts
// projected from the corresponding area-light centre with a finite-source penumbra.
const W=96,H=80, width=22,height=16

export function makeLashShadow(THREE){
  const pixels=new Uint8Array(W*H*4),opticalDepth=new Float32Array(pixels.length)
  const texture=new THREE.DataTexture(pixels,W,H,THREE.RGBAFormat)
  texture.minFilter=texture.magFilter=THREE.LinearFilter;texture.name='Posed cilia shadow planes';texture.needsUpdate=true
  const lights=[new THREE.Vector3(),new THREE.Vector3()],keyHead=new THREE.Vector3(),fillHead=new THREE.Vector3(),sizes=new Float32Array(2)
  let mesh=null,lastVersion=-1,updates=0,lastCheck=-100,meta=null,centres=null

  function bind(candidate){
    if(candidate===mesh)return
    const dimensions=candidate?.geometry?.userData?.strands
    mesh=dimensions?candidate:null;meta=mesh?dimensions:null;lastVersion=-1;lastCheck=-100
    centres=meta?new Float32Array(meta.count*(meta.segments+1)*4):null
  }
  function capture(){
    const xyz=mesh.geometry.getAttribute('position').array
    mesh.updateMatrix();const m=mesh.matrix.elements
    for(let i=0;i<centres.length/4;i++){
      const base=i*meta.sides*3;let x=0,y=0,z=0
      for(let k=0;k<meta.sides;k++){const j=base+3*k;x+=xyz[j];y+=xyz[j+1];z+=xyz[j+2]}
      x/=meta.sides;y/=meta.sides;z/=meta.sides
      const c=i*4;centres[c]=m[0]*x+m[4]*y+m[8]*z+m[12];centres[c+1]=m[1]*x+m[5]*y+m[9]*z+m[13]
      centres[c+2]=m[2]*x+m[6]*y+m[10]*z+m[14];centres[c+3]=Math.hypot(xyz[base]-x,xyz[base+1]-y,xyz[base+2]-z)
    }
  }
  function deposit(a,b,l,box,plane,channel){
    const x1=centres[a],y1=centres[a+1],z1=centres[a+2],x2=centres[b],y2=centres[b+1],z2=centres[b+2]
    const dz=(z1+z2)*.5-plane
    if(dz<=0 || dz>l.z-plane)return
    const q1=(plane-l.z)/(z1-l.z),q2=(plane-l.z)/(z2-l.z)
    const u1=l.x+(x1-l.x)*q1,v1=l.y+(y1-l.y)*q1,u2=l.x+(x2-l.x)*q2,v2=l.y+(y2-l.y)*q2
    const r=Math.max(.006,.5*(centres[a+3]*q1+centres[b+3]*q2)),separation=dz/Math.max(1,l.z-plane-dz)
    const blur=Math.hypot(.12,r,.31*box*separation),range=blur*1.65
    const left=Math.max(0,Math.floor((Math.min(u1,u2)-range+width/2)*W/width)),right=Math.min(W-1,Math.floor((Math.max(u1,u2)+range+width/2)*W/width))
    const down=Math.max(0,Math.floor((Math.min(v1,v2)-range+height/2)*H/height)),up=Math.min(H-1,Math.floor((Math.max(v1,v2)+range+height/2)*H/height))
    const dx=u2-u1,dy=v2-v1,lenSq=Math.max(.000001,dx*dx+dy*dy),gain=.8*r/blur,inv=1/(range*range)
    for(let y=down;y<=up;y++)for(let x=left;x<=right;x++){
      const vx=(x+.5)*width/W-width/2-u1,vy=(y+.5)*height/H-height/2-v1,t=Math.max(0,Math.min(1,(vx*dx+vy*dy)/lenSq))
      const ddx=vx-dx*t,ddy=vy-dy*t,k=1-(ddx*ddx+ddy*ddy)*inv
      if(k>0)opticalDepth[4*(y*W+x)+channel]+=gain*k*k
    }
  }
  function update(key,fill,keySize,fillSize,eyeToHead){
    if(!mesh)return false
    const now=performance.now(),version=mesh.geometry.getAttribute('position').version
    if(now-lastCheck<33 && lastVersion>=0)return true
    keyHead.copy(key).applyMatrix3(eyeToHead);fillHead.copy(fill).applyMatrix3(eyeToHead)
    const boxes=[Math.hypot(keySize.x,keySize.y)/Math.SQRT2,Math.hypot(fillSize.x,fillSize.y)/Math.SQRT2]
    if(version===lastVersion&&lights[0].distanceToSquared(keyHead)<.003&&lights[1].distanceToSquared(fillHead)<.003&&Math.abs(sizes[0]-boxes[0])+Math.abs(sizes[1]-boxes[1])<.02)return true
    if(version!==lastVersion)capture()
    lastCheck=now;lastVersion=version;lights[0].copy(keyHead);lights[1].copy(fillHead);sizes.set(boxes)
    opticalDepth.fill(0)
    for(let i=0;i<2;i++)for(let j=0;j<2;j++){
      const plane=j?12.7:9, channel=i*2+j
      if(lights[i].z<plane+1)continue
      for(let h=0;h<meta.count;h++){
        const base=h*(meta.segments+1)*4
        for(let s=0;s<meta.segments;s+=2)deposit(base+4*s,base+4*Math.min(s+2,meta.segments),lights[i],boxes[i],plane,channel)
      }
    }
    for(let i=0;i<pixels.length;i++)pixels[i]=Math.min(255,Math.round(opticalDepth[i]*255))
    texture.needsUpdate=true;updates++;return true
  }
  return {texture,bind,update,getStats:()=>({lashShadowStrands:meta?.count??0,lashShadowUpdates:updates}),dispose:()=>texture.dispose()}
}
