// Isolated upper-lid candidate. Geometry is in mm, and the optical axis is +Z.
// Update the existing anatomy first, then call this modifier with the same pose.
// It retains the original margin, skin material coordinates and external mesh.
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x))
const mix=(a,b,t)=>a+(b-a)*t
function smooth(a,b,x){const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)}
function bridge(t,a,b,ma,mb){
  return (1-t)*(1-t)*((1+2*t)*a+t*ma)+t*t*((3-2*t)*b+(t-1)*mb)
}
function supported(front,minimum,roll=.16){
  if(!Number.isFinite(minimum))return front
  const h=Math.max(0,1-Math.abs(front-minimum)/roll)
  return Math.max(front,minimum)+.25*roll*h*h
}

// Front surface of the rotated cornea and sclera, using the same anatomical
// model as the optical renderer. At high gaze angles the cap is eccentric.
function contactSurface(yaw,pitch,mirror){
  const R=12,RC=7.8,q=-.26,join=Math.sqrt(R*R-5.8**2)
  const apex=join+5.8**2/(RC*(1+Math.sqrt(1-(1+q)*5.8**2/RC**2)))
  const nx=mirror*Math.sin(yaw)*Math.cos(pitch),ny=Math.sin(pitch),nz=Math.cos(yaw)*Math.cos(pitch)
  const lin=2*RC-2*(1+q)*apex,c=(1+q)*apex**2-2*RC*apex,A=1+q*nz*nz
  return (x,y)=>{
    const r2=x*x+y*y
    if(r2>144)return -Infinity
    const s=Math.sqrt(144-r2),t=nx*x+ny*y,B=nz*(2*q*t+lin)
    const disc=B*B-4*A*(r2+q*t*t+lin*t+c)
    if(disc<0)return s
    const z=(-B+Math.sqrt(disc))/(2*A)
    return t+nz*z>=join?Math.max(s,z):s
  }
}

function dimension(bind){
  let columns=1
  while(columns<bind.count&&Math.abs(bind.getZ(columns))<1.e-7)columns++
  if(columns<2||bind.count%columns)throw Error('Upper eyelid requires a rectangular material grid.')
  const rows=bind.count/columns
  const distance=Float64Array.from({length:rows},(_,j)=>bind.getZ(j*columns))
  if(rows<8||distance.at(-1)<14)throw Error('Upper eyelid material grid is incomplete.')
  return {columns,rows,distance}
}

function lerpRow(a,n,i,row,coordinate){
  const j=Math.max(0,Math.min(Math.floor(row),a.length/(3*n)-2))
  const k=3*(j*n+i)+coordinate
  return mix(a[k],a[k+3*n],row-j)
}

function rowAt(a,n,i,coordinate,value){
  let low=0,high=a.length/(3*n)-1
  while(high-low>1){
    const mid=(low+high)>>1
    if(a[3*(mid*n+i)+coordinate]<value)low=mid
    else high=mid
  }
  const k=3*(low*n+i)+coordinate,d=a[k+3*n]-a[k]
  return low+clamp((value-a[k])/(d||1),0,1)
}

function rowAtDistance(dist,value){
  let j=0
  while(j<dist.length-2&&dist[j+1]<value)j++
  return j+clamp((value-dist[j])/(dist[j+1]-dist[j]),0,1)
}

// At oblique gaze the cornea can bring two portions of the returning fold
// together. The strip after the turn lies in front of the earlier strip.
// Compare overlapping line segments, not just matching material indices.
function separateFoldRows(a,n,i,firstTurn,lastRow,distance){
  let largest=0
  for(let j=firstTurn;j<=lastRow;j++){
    const end=3*(j*n+i),start=end-3*n
    const y0=a[start+1],y1=a[end+1],dy=y1-y0
    if(Math.abs(dy)<1.e-7)continue
    const z0=a[start+2],before=a[end+2]
    let nextZ=before
    for(let k=0;k<=j-2;k++){
      const lo=3*(k*n+i),hi=lo+3*n,ya=a[lo+1],yb=a[hi+1],oldDy=yb-ya
      if(Math.abs(oldDy)<1.e-7)continue
      const left=Math.max(Math.min(y0,y1),Math.min(ya,yb))
      const right=Math.min(Math.max(y0,y1),Math.max(ya,yb))
      if(left>right)continue
      for(let side=0;side<2;side++){
        const y=side?right:left,f=(y-y0)/dy
        if(f<.001)continue
        const g=(y-ya)/oldDy,oldZ=mix(a[lo+2],a[hi+2],g)
        const materialGap=mix(distance[j-1],distance[j],f)-mix(distance[k],distance[k+1],g)
        const clearance=.010*smooth(.01,.24,materialGap)+.025*smooth(.14,.80,materialGap)
        nextZ=Math.max(nextZ,z0+(oldZ+clearance-z0)/f)
      }
    }
    a[end+2]=nextZ;largest=Math.max(largest,nextZ-before)
  }
  return largest
}

function controls(x,source,n,i,dist,blink,pitch,contact,knots,ys,zs,my,mz){
  const t=clamp((x+14.15)/28.15,0,1)
  const arch=Math.max(0,Math.sin(Math.PI*t)),nasal=1-t
  const open=1-blink
  // Medial and lateral fibres release before the loaded central sheet.
  // A uniform return across the aperture makes a cut from corner to corner.
  const centralAttachment=smooth(.08,.37,t)*(1-smooth(.65,.96,t))
  const folding=(1-smooth(.10,.90,blink))*(.36+.64*arch)*(.32+.68*centralAttachment)*(1-.13*smooth(.10,.55,pitch))
  const cover=smooth(-13.85,-9.60,x)*(1-smooth(9.25,13.75,x))
  const y0=source[i*3+1],z0=source[i*3+2]
  const sample=y=>lerpRow(source,n,i,rowAt(source,n,i,1,y),2)
  const broad=y=>.5*(sample(y-.89)+sample(y+1.18))
  const shape=arch**.92
  const height=mix(.67+2.41*shape+.13*Math.sin(2*Math.PI*t),
                   .62+5.48*shape+.25*Math.sin(2*Math.PI*t),blink)
  const end=y0+height, dPlate=1.30+1.24*shape
  const shoulder=(.73+.24*t)*shape
  const deepestY=end+.20+.19*folding*shoulder
  const hoodY=end+.48+.30*blink-(.55+.34*shoulder)*folding
  const span=knots
  span[0]=0;span[1]=dPlate*.48;span[2]=dPlate;span[3]=dPlate+.53
  span[4]=dPlate+1.18;span[5]=dPlate+2.44;span[6]=dPlate+4.70;span[7]=dPlate+6.68
  ys[0]=y0;zs[0]=z0;ys[1]=y0+.46*height;ys[2]=end
  const floor=y=>contact(x,y)+.245
  // A tensioned strip spans the moving margin and the superior tarsal edge.
  // The optical surface is a one-sided support, not the shape of the whole strip.
  const zEnd=Math.max(floor(end),broad(end)-(.14+.22*blink)*shape)
  const pos=.46,midY=ys[1]
  const normalSag=.16*open+.085*blink
  const zChord=mix(z0,zEnd,pos)+normalSag*shape
  zs[1]=Math.max(floor(midY),mix(zChord,broad(midY)-.32*blink*shape,.2))
  zs[2]=zEnd
  ys[3]=deepestY
  zs[3]=Math.max(floor(ys[3]),broad(ys[3])-(.115+.28*folding*shoulder)*shape)
  ys[4]=hoodY
  const plateAtHood=mix(zs[1],zEnd,clamp((hoodY-midY)/(end-midY),0,1))
  const front=Math.max(broad(hoodY)-.04,plateAtHood+.14+.16*shoulder)
  zs[4]=Math.max(floor(hoodY),mix(broad(hoodY)-.12*shape,front,folding))
  ys[5]=end+1.35+.54*shape+.24*blink
  const outerSkin=broad(ys[5])+.13*shape*(.65+nasal)-.08*blink
  const preseptalPad=Math.max(outerSkin,zs[4]-.31-.20*shape)
  zs[5]=Math.max(floor(ys[5]),mix(outerSkin,preseptalPad,.68*folding*shape))
  // As the fold releases, the deep station, hood and orbital skin become a
  // single bending span. Keeping an open-eye lip here would leave two ridges.
  const release=smooth(.63,.995,blink)
  if(release>0){
    const finish=ys[5]+1.78,dy=finish-ys[1],last=broad(finish)
    const firstSlope=clamp((zs[1]-z0)/(ys[1]-y0),-.23,.35)*.60
    const lastSlope=clamp((broad(finish+.7)-broad(finish-.7))/1.4,-.50,.15)
    for(let k=2;k<=5;k++){
      const v=(ys[k]-ys[1])/dy
      const shallow=k===3?-.034*shape:k===4?.012*shape:0
      const relaxed=bridge(v,zs[1],last,firstSlope*dy,lastSlope*dy)+shallow
      zs[k]=mix(zs[k],Math.max(floor(ys[k]),relaxed),release)
    }
  }
  for(let k=6;k<8;k++){
    const row=rowAtDistance(dist,span[k])
    ys[k]=lerpRow(source,n,i,row,1);zs[k]=lerpRow(source,n,i,row,2)
  }
  // The final two stations use the existing orbital skin and its tangent.
  // Interior tangents allow a true return of the surface at the loaded fold.
  for(let k=1;k<7;k++){
    const sa=span[k]-span[k-1],sb=span[k+1]-span[k]
    const ya=(ys[k]-ys[k-1])/sa,yb=(ys[k+1]-ys[k])/sb
    const za=(zs[k]-zs[k-1])/sa,zb=(zs[k+1]-zs[k])/sb
    // Limit tangents independently in the two section directions. The
    // prescribed undercut may turn; interpolation must not invent another one.
    my[k]=ya*yb>0?3*(sa+sb)/((2*sb+sa)/ya+(sb+2*sa)/yb):0
    mz[k]=za*zb>0?3*(sa+sb)/((2*sb+sa)/za+(sb+2*sa)/zb):0
  }
  // A return in Y and an extremum in Z at the same material point would create
  // a cusp with a zero tangent. Offset those extrema along the section and keep
  // the sheet travelling anteriorly through both bends. At a Y turning point
  // the local bending radius is (dZ/ds)^2 / abs(d²Y/ds²).
  const returnAmount=Math.max(0,ys[3]-ys[4])
  for(let k=3;k<=4;k++)if(returnAmount>0&&my[k]===0){
    const left=span[k]-span[k-1],right=span[k+1]-span[k]
    const a=6*(ys[k-1]-ys[k])/(left*left)+2*my[k-1]/left
    const b=6*(ys[k+1]-ys[k])/(right*right)-2*my[k+1]/right
    const radius=k===3?.175+.075*shape:.295+.16*shape
    const curved=Math.min(1.85,Math.sqrt(radius*.5*(Math.abs(a)+Math.abs(b))))
    mz[k]=mix(mz[k],curved,smooth(.015,.24,returnAmount))
  }
  my[0]=(ys[1]-ys[0])/(span[1]-span[0]);mz[0]=(zs[1]-zs[0])/(span[1]-span[0])
  const r0=rowAtDistance(dist,span[7]-.22),r1=rowAtDistance(dist,span[7]+.22)
  my[7]=(lerpRow(source,n,i,r1,1)-lerpRow(source,n,i,r0,1))/.44
  mz[7]=(lerpRow(source,n,i,r1,2)-lerpRow(source,n,i,r0,2))/.44
  return cover
}

export function createLidSheetCandidate(T,anatomy,options={}){
  const mesh=anatomy.group.children.find(o=>o.name.startsWith('Upper eyelid,'))
  if(!mesh)throw Error('Missing upper-lid skin')
  const base=mesh.geometry,bind=base.getAttribute('skinBind')
  const {columns:n,rows,distance}=dimension(bind),candidate=base.clone()
  const dst=candidate.attributes.position,basePos=base.attributes.position
  const parameters=Array.from({length:5},()=>new Float64Array(8))
  const [knots,ys,zs,my,mz]=parameters
  const mirror=mesh.scale.x<0?-1:1
  const strength=clamp(options.strength??1,0,1)
  const defer=options.deferSourceNormals===true
  if(defer){
    // Three shares geometry.userData on clone(). This opt-in applies to the
    // hidden input only; validation may still choose to render both meshes.
    candidate.userData={...base.userData}
    base.userData.deferNormalsToModifier=true
  }
  dst.setUsage(T.DynamicDrawUsage);candidate.attributes.normal.setUsage(T.DynamicDrawUsage)
  mesh.geometry=candidate
  let disposed=false,lastVersion=-1,lastBlink=-1,lastYaw=0,lastPitch=0,stats={}
  function update({blink=0,gazeYaw=0,gazePitch=0}={}){
    if(disposed)return
    const b=clamp(blink,0,1),yaw=clamp(gazeYaw,-.74,.74),pitch=clamp(gazePitch,-.58,.58)
    if(lastVersion===basePos.version&&b===lastBlink&&yaw===lastYaw&&pitch===lastPitch)return
    lastVersion=basePos.version;lastBlink=b;lastYaw=yaw;lastPitch=pitch
    const s=basePos.array,a=dst.array,contact=contactSurface(yaw,pitch,mirror)
    a.set(s)
    let negative=0,centralPeak=-Infinity,mostReturn=0,returnExtent=0,foldContact=0
    for(let i=0;i<n;i++){
      const x=s[i*3]
      if(x<=-13.85||x>=13.75||strength===0)continue
      const cover=strength*controls(x,s,n,i,distance,b,pitch,contact,knots,ys,zs,my,mz)
      let k=0,prev=s[i*3+1],highY=prev,firstTurn=-1,lastFold=0
      for(let j=1;j<rows&&distance[j]<knots[7];j++){
        const d=distance[j],offset=3*(j*n+i)
        while(k<6&&d>knots[k+1])k++
        const gap=knots[k+1]-knots[k],t=(d-knots[k])/gap
        const y=bridge(t,ys[k],ys[k+1],my[k]*gap,my[k+1]*gap)
        const z=bridge(t,zs[k],zs[k+1],mz[k]*gap,mz[k+1]*gap)
        const fittedY=mix(s[offset+1],y,cover),bounded=supported(z,contact(x,fittedY)+.215)
        a[offset+1]=fittedY;a[offset+2]=mix(s[offset+2],bounded,cover)
        if(fittedY<prev){negative++;mostReturn=Math.min(mostReturn,fittedY-prev);if(firstTurn<0)firstTurn=j}
        if(d<knots[5]+.8){
          lastFold=j;highY=Math.max(highY,fittedY);returnExtent=Math.max(returnExtent,highY-fittedY)
        }
        if(Math.abs(x)<4&&d<knots[3])centralPeak=Math.max(centralPeak,a[offset+2])
        prev=fittedY
      }
      if(firstTurn>=0)foldContact=Math.max(foldContact,separateFoldRows(a,n,i,firstTurn,lastFold,distance))
    }
    dst.needsUpdate=true;candidate.computeVertexNormals()
    stats={blink:b,foldReturnSteps:negative,largestNegativeYStepMm:mostReturn,maximumProjectedRolloverMm:returnExtent,
      centralPlatePeakZMm:centralPeak,maximumFoldContactCorrectionMm:foldContact,columns:n,rows,sourceMarginCopiedExactly:true}
  }
  update(anatomy.getStats?.()??{})
  return {mesh,geometry:candidate,sourceGeometry:base,update,getStats:()=>({...stats}),
    dispose(){
      if(disposed)return
      if(defer){
        if(base.userData.contactNormalsPending)base.computeVertexNormals()
        delete base.userData.deferNormalsToModifier
        delete base.userData.contactNormalsPending
      }
      mesh.geometry=base;candidate.dispose();disposed=true
    }}
}
