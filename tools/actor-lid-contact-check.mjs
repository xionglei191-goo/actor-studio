// Independent CPU ray/triangle inspection for the private studio route.
// Uses the rendered GLB sclera and the optical cap's actual indexed triangles.
function projectedDepth(eye,yaw,pitch){
  const bins=new Map(),step=.7,sign=eye.old.side==='Left'?1:-1
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cx=Math.cos(pitch),sx=-Math.sin(pitch)
  const rotate=(x,y,z)=>{
    const yy=cx*y-sx*z,zz=sx*y+cx*z
    return [sign*(cy*x+sy*zz),yy,-sy*x+cy*zz]
  }
  function add(points,index){
    for(let k=0;k<index.count;k+=3){
      const a=points[index.getX(k)],b=points[index.getX(k+1)],c=points[index.getX(k+2)]
      if(Math.max(a[2],b[2],c[2])<=0)continue
      const xmin=Math.floor(Math.min(a[0],b[0],c[0])/step),xmax=Math.floor(Math.max(a[0],b[0],c[0])/step)
      const ymin=Math.floor(Math.min(a[1],b[1],c[1])/step),ymax=Math.floor(Math.max(a[1],b[1],c[1])/step)
      const ax=a[0]-c[0],ay=a[1]-c[1],bx=b[0]-c[0],by=b[1]-c[1],den=ax*by-ay*bx
      if(Math.abs(den)<1e-8)continue
      const tri=[c[0],c[1],by/den,-bx/den,-ay/den,ax/den,c[2],a[2]-c[2],b[2]-c[2]]
      for(let y=ymin;y<=ymax;y++)for(let x=xmin;x<=xmax;x++){const key=y*128+x;if(!bins.has(key))bins.set(key,[]);bins.get(key).push(tri)}
    }
  }
  const old=eye.old,sclera=old.parts.find(p=>p.mesh.name===old.spec.meshNames.sclera),c=old.spec.center,ps=[]
  for(let j=0;j<sclera.base.length;j+=3)ps.push(rotate((sclera.base[j]-c[0])*1000,(sclera.base[j+1]-c[1])*1000,(sclera.base[j+2]-c[2])*1000))
  add(ps,sclera.mesh.geometry.index)
  const cap=eye.optical.group.getObjectByName('Analytic anterior cornea').geometry,attr=cap.attributes.position,pc=[],s=eye.limbus.scale
  for(let j=0;j<attr.count;j++)pc.push(rotate(s*attr.getX(j),s*attr.getY(j),s*attr.getZ(j)+eye.limbus.offset))
  add(pc,cap.index)
  return (x,y)=>{
    const tris=bins.get(Math.floor(y/step)*128+Math.floor(x/step));let z=-Infinity
    if(tris)for(const t of tris){
      const dx=x-t[0],dy=y-t[1],a=t[2]*dx+t[3]*dy,b=t[4]*dx+t[5]*dy
      if(a>=-1e-6&&b>=-1e-6&&a+b<=1.000001)z=Math.max(z,t[6]+a*t[7]+b*t[8])
    }
    return z
  }
}

export function checkKnotMidpoints(owner,system,bridge){
  const blink=[0,.13,.28,.43,.55,.66,.76,.86,.94,1],pitches=[-.58,-.28,0,.28,.58],report={solver:'cached',thresholdMm:-.01,cases:0,groups:{},byYaw:{}}
  const states=system.eyes.map(e=>({euler:e.old.euler.clone(),rotation:e.old.rotation.clone(),blink:e.old.uniforms.eyeBlink.value}))
  bridge.setEnabled(true);bridge.setSolver('cached')
  try{
    for(const yaw of [-.01,0,.01])for(let py=0;py<pitches.length-1;py++){
      const pitch=(pitches[py]+pitches[py+1])/2
      const rigs=system.eyes.map(e=>({e,ray:projectedDepth(e,yaw,pitch),rig:owner.getObjectByName('Fitted lid tissue '+e.old.side)}))
      const byYaw=report.byYaw[String(yaw)]??={samples:0,belowTolerance:0,minMm:Infinity}
      for(let bi=0;bi<blink.length-1;bi++){
        const b=(blink[bi]+blink[bi+1])/2;report.cases++
        for(const {e} of rigs){e.old.euler.set(-pitch,yaw,0,'YXZ');e.old.rotation.makeRotationFromEuler(e.old.euler);e.old.uniforms.eyeBlink.value=b}
        bridge.update()
        for(const {e,ray,rig} of rigs)for(const m of rig.children){
          const kind=m.geometry.hasAttribute('skinBind')?'skin':m.name.includes('palpebral margin')?'margin':null
          if(!kind)continue
          const group=report.groups[kind]??={samples:0,belowTolerance:0,minMm:Infinity,worst:null}
          const p=m.geometry.attributes.position,ix=m.geometry.index
          const measure=(x,y,z,type)=>{
            if(x*x+y*y>174)return
            const front=ray(x,y);if(!Number.isFinite(front))return
            const clearance=z-front
            for(const dest of [group,byYaw]){
              dest.samples++;if(clearance<report.thresholdMm)dest.belowTolerance++
              if(clearance<dest.minMm)dest.minMm=clearance
            }
            if(clearance===group.minMm)group.worst={side:e.old.side,mesh:m.name,kind:type,blink:b,yaw,pitch,x,y}
          }
          for(let i=bi%7;i<p.count;i+=7)measure(p.getX(i),p.getY(i),p.getZ(i),'vertex')
          for(let i=3*(bi%11);i<ix.count;i+=33){
            const a=ix.getX(i),b=ix.getX(i+1),c=ix.getX(i+2)
            measure((p.getX(a)+p.getX(b)+p.getX(c))/3,(p.getY(a)+p.getY(b)+p.getY(c))/3,(p.getZ(a)+p.getZ(b)+p.getZ(c))/3,'triangle centroid')
          }
        }
      }
    }
  }finally{
    for(const [i,e] of system.eyes.entries()){e.old.euler.copy(states[i].euler);e.old.rotation.copy(states[i].rotation);e.old.uniforms.eyeBlink.value=states[i].blink}
    bridge.update()
  }
  return report
}
