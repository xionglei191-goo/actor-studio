import fs from 'node:fs/promises'
import path from 'node:path'
import * as T from 'three'
import {createAnatomy} from '../web/ocular/anatomy.js'
import {createLidSheetCandidate} from '../web/ocular/lid-sheet-v5.js'
import {requireWritableEyelidOutput} from './eyelid-archive.mjs'

const dir=path.resolve(process.argv[2]??'.cache/eyelid-v5')
requireWritableEyelidOutput(process.cwd(),dir)
await fs.mkdir(dir,{recursive:true})
const positions=[[0,0],[.32,.22],[.45,.30],[-.45,-.32],[.52,-.30],[-.52,.35],[.64,-.43]]
const cross=(ya,za,yb,zb,yc,zc)=>(yb-ya)*(zc-za)-(zb-za)*(yc-ya)
const makeGrid=(mesh,n)=>({a:mesh.geometry.attributes.position.array,n,m:mesh.geometry.attributes.position.count/n})
function anteriorZ({a,n,m},x,y){
  let low=0,high=n-1
  if(x<a[0]||x>a[3*high])return -Infinity
  while(high-low>1){const mid=(low+high)>>1;if(a[3*mid]<x)low=mid;else high=mid}
  const t=(x-a[low*3])/(a[high*3]-a[low*3])
  let yp=0,zp=0,maximum=-Infinity
  for(let j=0;j<m;j++){
    const k=3*(j*n+low)
    const yy=a[k+1]+t*(a[k+4]-a[k+1]),zz=a[k+2]+t*(a[k+5]-a[k+2])
    if(j&&y>=Math.min(yp,yy)&&y<=Math.max(yp,yy)&&Math.abs(yy-yp)>1.e-10)
      maximum=Math.max(maximum,zp+(zz-zp)*(y-yp)/(yy-yp))
    yp=yy;zp=zz
  }
  return maximum
}
function contact(grids,mirror,yaw,pitch){
  const r=new T.Euler(-pitch,mirror*yaw,0,'YXZ'),p=new T.Vector3()
  let minimum=Infinity,holes=0,protrusions=0
  for(let j=0;j<28;j++)for(let i=0;i<96;i++){
    const radius=5.8*j/27,theta=2*Math.PI*i/96,r2=radius*radius
    const z=12.943707506224468-r2/(7.8*(1+Math.sqrt(1-.74*r2/7.8**2)))
    p.set(radius*Math.cos(theta),radius*Math.sin(theta),z).applyEuler(r)
    const front=Math.max(...grids.map(g=>anteriorZ(g,p.x,p.y)))
    if(!Number.isFinite(front)){holes++;continue}
    const clearance=front-p.z;minimum=Math.min(minimum,clearance)
    if(clearance<0)protrusions++
  }
  return {sampleEvaluations:28*96,minimumProjectedMm:minimum,holes,protrusions}
}
function inspect(sheet,n,source,record){
  const pos=sheet.geometry.attributes.position.array,bind=sheet.geometry.attributes.skinBind
  let rows=0
  while(rows<bind.count/n&&bind.getZ(rows*n)<10)rows++
  let crossings=0,rimError=0,minProjection=Infinity,peak=-Infinity,basePeak=-Infinity
  const sections=[]
  for(let i=0;i<n;i++){
    const x=pos[3*i]
    for(let k=0;k<3;k++)rimError=Math.max(rimError,Math.abs(pos[3*i+k]-source[3*i+k]))
    if(x<=-13.9||x>=13.8)continue
    const value=(j,k)=>pos[3*(j*n+i)+k]
    if(record&&[-8,-4,0,4,8].some(xx=>Math.abs(x-xx)<.14))
      sections.push({x,materialRows:Array.from({length:rows},(_,j)=>{const off=3*(j*n+i);return [
        +bind.getZ(j*n+i).toFixed(4),+source[off+1].toFixed(4),+source[off+2].toFixed(4),
        +pos[off+1].toFixed(4),+pos[off+2].toFixed(4)]})})
    for(let j=0;j<rows-1;j++){
      const ya=value(j,1),za=value(j,2),yb=value(j+1,1),zb=value(j+1,2)
      minProjection=Math.min(minProjection,yb-ya)
      if(Math.abs(x)<4&&bind.getZ(j*n+i)<2.5&&bind.getZ(j*n+i)>.2){
        peak=Math.max(peak,za);basePeak=Math.max(basePeak,source[3*(j*n+i)+2])
      }
      for(let k=j+2;k<rows-1;k++){
        const yc=value(k,1),yd=value(k+1,1)
        if(Math.max(ya,yb)<=Math.min(yc,yd)||Math.max(yc,yd)<=Math.min(ya,yb))continue
        const zc=value(k,2),zd=value(k+1,2)
        if(cross(ya,za,yb,zb,yc,zc)*cross(ya,za,yb,zb,yd,zd)<-1.e-12&&
           cross(yc,zc,yd,zd,ya,za)*cross(yc,zc,yd,zd,yb,zb)<-1.e-12)crossings++
      }
    }
  }
  return {crossings,rimError,minProjection,peak,basePeak,sections}
}
const report={units:'millimetres',scope:'YZ cuts at every tested mesh column; anterior intersection of real posed surfaces. Samples do not prove continuous 3D nonintersection.',
  poses:[],sections:[],neutral:{},maximumRimError:0,maximumSectionCrossings:0,minimumClearance:Infinity}
for(const side of ['left','right']){
  const anatomy=createAnatomy(T,{side,seed:9217}),sheet=createLidSheetCandidate(T,anatomy)
  const top=sheet.mesh,n=sheet.getStats().columns,grids=anatomy.group.children
    .filter(o=>o.isMesh&&/eyelid,|palpebral margin/.test(o.name)).map(o=>makeGrid(o,/margin/.test(o.name)?173:n))
  for(const [yaw,pitch] of positions){
    const outcome={side,yaw,pitch,maximumSectionCrossings:0,atBlink:0}
    for(let j=0;j<=12;j++){
      const blink=j/12,pose={blink,gazeYaw:yaw,gazePitch:pitch}
      anatomy.setPose(pose);sheet.update(pose)
      const save=side==='left'&&yaw===0&&[0,6,12].includes(j)
      const v=inspect(sheet,n,sheet.sourceGeometry.attributes.position.array,save)
      if(v.crossings>outcome.maximumSectionCrossings){outcome.maximumSectionCrossings=v.crossings;outcome.atBlink=blink}
      report.maximumRimError=Math.max(report.maximumRimError,v.rimError)
      report.maximumSectionCrossings=Math.max(report.maximumSectionCrossings,v.crossings)
      if(save){
        report.sections.push({blink,samples:v.sections})
        report.neutral[blink]={...sheet.getStats(),baseCentralPeakZMm:v.basePeak,centralPeakZMm:v.peak,
          centralPeakChangeMm:v.peak-v.basePeak,intersections:v.crossings}
      }
    }
    outcome.closed=contact(grids,side==='left'?1:-1,yaw,pitch)
    report.minimumClearance=Math.min(report.minimumClearance,outcome.closed.minimumProjectedMm)
    report.poses.push(outcome)
  }
  sheet.dispose();anatomy.dispose()
}
await fs.writeFile(path.join(dir,'geometry-check.json'),JSON.stringify(report,null,2))
const failed=report.poses.filter(p=>p.maximumSectionCrossings||p.closed.protrusions||p.closed.holes)
console.log(JSON.stringify({maximumRimError:report.maximumRimError,maximumSectionCrossings:report.maximumSectionCrossings,
  minimumClearance:report.minimumClearance,failed},null,2))
if(failed.length||report.maximumRimError)process.exitCode=1
