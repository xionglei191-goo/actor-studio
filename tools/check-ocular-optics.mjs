import {chromium} from 'playwright-core'
import {readFile,writeFile} from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import * as THREE from 'three'
import {createOpticalEye,corneaSag,ocularGeometry} from '../web/ocular/optics.js'

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const fail=message=>{throw Error(message)}
const p=ocularGeometry, limb=Math.sqrt(p.globeRadius**2-p.limbusRadius**2),apex=limb+corneaSag(p.limbusRadius),backApex=apex-p.corneaThickness
const irisZ=backApex-p.chamberDepth

// Reverse a ray from the pupil. Solve both conic surface crossings by bisection,
// independently of the quadratic solver used by the fragment shader.
function cross(origin,direction,apex,radius,q,n0,n1){
  const residual=t=>{const x=origin[0]+direction[0]*t,z=origin[1]+direction[1]*t;return z-apex+corneaSag(Math.abs(x),radius,q)}
  let lo=0,hi=(apex-origin[1]+.02)/direction[1]
  if(!(residual(lo)<=0&&residual(hi)>0))fail('unbracketed interface')
  for(let i=0;i<44;i++){const mid=(lo+hi)/2;if(residual(mid)<0)lo=mid;else hi=mid}
  const x=origin[0]+direction[0]*hi,z=origin[1]+direction[1]*hi, nz=radius-(1+q)*(apex-z),l=Math.hypot(x,nz)
  const normal=[x/l,nz/l],tangent=[nz/l,-x/l],s=(direction[0]*tangent[0]+direction[1]*tangent[1])*n0/n1,c=Math.sqrt(1-s*s)
  return {origin:[x,z],direction:[tangent[0]*s+normal[0]*c,tangent[1]*s+normal[1]*c]}
}
function ray(x,a){
  const e=Math.max(0,Math.min(1,(x/p.irisRadius-.67)/.33)),z=irisZ-.88*e*e*(3-2*e)
  const b=cross([x,z],[Math.sin(a),Math.cos(a)],backApex,p.backRadius,0,p.aqueousIor,p.corneaIor)
  return cross(b.origin,b.direction,apex,p.frontRadius,p.frontQ,p.corneaIor,1)
}
const par=ray(0,.005), depth=apex-(par.origin[1]-par.origin[0]*par.direction[1]/par.direction[0]);let lo=-.1,hi=.1
for(let i=0;i<40;i++){const mid=(lo+hi)/2;if(ray(.1,mid).direction[0]<0)lo=mid;else hi=mid}
const mag=ray(.1,(lo+hi)/2).origin[0]/.1, axial=ray(0,0)
if(Math.abs(axial.direction[0])>1e-8||depth<=2||depth>=apex-irisZ||mag<1.05||mag>1.25)fail('paraxial geometry')
const model=createOpticalEye(THREE),un=model.group.children[0].material.uniforms,st=un.uStructure.value.image.data,fi=un.uFiber.value.image.data
let suspendedSamples=0
for(let k=0;k<st.length;k+=4){
  const voidRadius=st[k+1]/255*2,center=fi[k+1]/255*.22-.02,radius=fi[k+2]/255*.065,off=fi[k]/255*.23
  if(voidRadius<.60 && radius>.013 && off<radius*.75 && center-radius>.008)suspendedSamples++
}
if(suspendedSamples<10)fail('no tubes spanning subtracted recesses')
model.setPose({gazePitch:.24});const pitchUpY=new THREE.Vector3(0,0,1).applyMatrix3(un.uEyeToHead.value).y
if(Math.abs(pitchUpY-Math.sin(.24))>1e-6)fail('head-space pitch does not follow the globe')

function checkSharedSoftboxes(left){
  const right=createOpticalEye(THREE),head=new THREE.Group(),camera=new THREE.PerspectiveCamera()
  const eyes=[left,right],up=new THREE.Vector3(0,1,0),origin=new THREE.Vector3(),report=[]
  head.add(left.group,right.group);left.group.position.x=31.5;right.group.position.x=-31.5
  left.group.rotation.set(-.08,-.17,0,'YXZ');right.group.rotation.set(.06,.15,0,'YXZ');head.rotation.set(.1,.34,-.16)
  camera.position.set(0,1,210);camera.updateMatrixWorld()
  const standard={keyPosition:[-36,35,52],fillPosition:[35,12,40],keySize:[18,12],fillSize:[15,20]}
  const custom={...standard,keyTarget:[12,2,-6],fillTarget:[-7,8,1]}
  const rolled={...standard,keyBasis:{right:[.6,.8,0],up:[-.8,.6,0]},fillBasis:{right:[0,0,1],up:[1,0,0]}}
  const metres={keyPosition:[-.18,1.65,.43],fillPosition:[.25,1.53,.39],keyTarget:[0,1.4,.11],fillTarget:[0,1.39,.10],keySize:[.11,.075],fillSize:[.12,.16]}
  for(const [caseName,lights,units] of [['origin',standard,1],['offAxisTarget',custom,1],['explicitRoll',rolled,1],['metreStage',metres,.001]]){
    head.scale.setScalar(units);head.position.set(0,units===.001?1.4:0,0);head.updateMatrixWorld(true)
    const caps=eyes.map(e=>{e.setLighting(lights);const mesh=e.group.children[0];mesh.onBeforeRender(null,null,camera);return mesh})
    let worstExpected=0,worstBetweenEyes=0
    for(const name of ['key','fill']){
      const centre=new THREE.Vector3().fromArray(lights[name+'Position']),target=lights[name+'Target']?new THREE.Vector3().fromArray(lights[name+'Target']):origin
      const aimed=new THREE.Matrix4().lookAt(centre,target,up),basis=lights[name+'Basis']
      const x=basis?new THREE.Vector3().fromArray(basis.right):new THREE.Vector3().setFromMatrixColumn(aimed,0)
      const y=basis?new THREE.Vector3().fromArray(basis.up):new THREE.Vector3().setFromMatrixColumn(aimed,1)
      const [width,height]=lights[name+'Size'],base=name==='key'?'uKey':'uFill'
      for(const sx of [-.5,.5])for(const sy of [-.5,.5]){
        const expected=centre.clone().addScaledVector(x,sx*width).addScaledVector(y,sy*height)
        const corners=caps.map(mesh=>{const u=mesh.material.uniforms,s=u[base+'Size'].value
          return u[base].value.clone().addScaledVector(u[base+'X'].value,sx*s.x).addScaledVector(u[base+'Y'].value,sy*s.y).applyMatrix4(mesh.matrixWorld)})
        worstExpected=Math.max(worstExpected,...corners.map(c=>c.distanceTo(expected)/units))
        worstBetweenEyes=Math.max(worstBetweenEyes,corners[0].distanceTo(corners[1])/units)
      }
    }
    if(Math.max(worstExpected,worstBetweenEyes)>1e-7)fail('Softbox corners disagree in '+caseName)
    report.push({case:caseName,maxErrorFromWorldCornersMm:worstExpected,maxInterocularCornerDifferenceMm:worstBetweenEyes})
  }
  right.dispose();head.remove(left.group,right.group);return report
}
const sharedSoftboxes=checkSharedSoftboxes(model)
const cpu={...model.getStats(),entrancePupilDepthMm:depth,entrancePupilMagnification:mag,axialDeviation:axial.direction[0],suspendedSamples,pitchUpY,sharedSoftboxes}
model.dispose()
function apparentRadius(r){
  let low=-.04,high=.4
  for(let i=0;i<34;i++){const mid=(low+high)/2;if(ray(r,mid).direction[0]<0)low=mid;else high=mid}
  return ray(r,(low+high)/2).origin[0]
}
const radii=Array.from({length:36},(_,i)=>{const v=.10+.47*i/35;return [2.15,3.4].map(r=>apparentRadius(r+v*(p.irisRadius-r)))})
const files=new Map(['anatomy.js','iris-maps.js','optics.js','optic-shader.js','lash-shadow.js'].map(name=>['/'+name,path.join(root,'web/ocular',name)]))
for(const n of ['three.module.js','three.core.js'])files.set('/'+n,path.join(root,'node_modules/three/build',n))
const browser=await chromium.launch({executablePath:process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11']})
try{
  const page=await browser.newPage({viewport:{width:522,height:522}}),errors=[],shaderWarnings=[]
  page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());else if(m.type()==='warning'&&/Shader|X3595/i.test(m.text()))shaderWarnings.push(m.text())})
  await page.route('http://ocular-check.local/**',async route=>{const url=new URL(route.request().url()),file=files.get(url.pathname)
    if(file)return route.fulfill({contentType:'text/javascript',body:await readFile(file,'utf8')})
    if(url.pathname==='/')return route.fulfill({contentType:'text/html',body:'<!doctype html><style>*{margin:0}canvas{display:block}</style>'})
    return route.fulfill({status:204})
  })
  await page.goto('http://ocular-check.local/')
  const gpu=await page.evaluate(async radii=>{
    const T=await import('/three.module.js'),{createOpticalEye}=await import('/optics.js')
    const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setSize(522,522);r.toneMapping=T.ACESFilmicToneMapping;r.setClearColor(0x28262a)
    document.body.appendChild(r.domElement);const s=new T.Scene(), c=new T.OrthographicCamera(-6.5,6.5,6.5,-6.5,.01,200),e=createOpticalEye(T);s.add(e.group)
    const gl=r.getContext(), info=gl.getExtension('WEBGL_debug_renderer_info')
    function paint(yaw,diameter,key){c.position.set(55*Math.sin(yaw),0,10+55*Math.cos(yaw));c.lookAt(0,0,10);e.setPose({pupilDiameter:diameter});e.setLighting({keyPosition:key,keySize:[18,12],keyIntensity:2.3,environmentIntensity:.42});r.render(s,c)
      const w=gl.drawingBufferWidth,h=gl.drawingBufferHeight,b=new Uint8Array(w*h*4);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,b);return b}
    const key=[-35,35,58],original=paint(0,4.3,key),side=paint(.37,4.3,key),large=paint(0,6.8,key),relit=paint(0,4.3,[35,35,58])
    const face=new T.Matrix4().lookAt(new T.Vector3(...key),new T.Vector3(),new T.Vector3(0,1,0))
    e.setLighting({keyBasis:{right:new T.Vector3().setFromMatrixColumn(face,1),up:new T.Vector3().setFromMatrixColumn(face,0).negate()}})
    const rolled=paint(0,4.3,key);e.setLighting({keyBasis:null});paint(0,4.3,key)
    function delta(a,b){let sum=0;for(let i=0;i<a.length;i+=4)sum+=Math.abs(a[i]-b[i])+Math.abs(a[i+1]-b[i+1])+Math.abs(a[i+2]-b[i+2]);return sum/(a.length*.75)}
    const rgb=(px,py)=>Array.from(original.slice(4*(px+522*py),4*(px+522*py)+3))
    const lum=(buf,r,a)=>{const x=Math.round(260.5+r*522/13*Math.cos(a)),y=Math.round(260.5+r*522/13*Math.sin(a)),k=4*(x+522*y);return .21*buf[k]+.72*buf[k+1]+.07*buf[k+2]}
    const detail=(buf,r,a)=>lum(buf,r,a)-.5*(lum(buf,r,a-.042)+lum(buf,r,a+.042))
    const pairs=[[],[]],annulus=[[],[],[]]
    for(const [a,b] of radii)for(let i=0;i<150;i++){
      const angle=(i+.5)*2*Math.PI/150
      if(angle>.21&&angle<.69||angle>2.03&&angle<2.69)continue
      pairs[0].push([detail(original,a,angle),detail(large,b,angle)]);pairs[1].push([detail(original,a,angle),detail(large,a,angle)])
      const c=rgb(Math.round(260.5+a*522/13*Math.cos(angle)),Math.round(260.5+a*522/13*Math.sin(angle)));for(let j=0;j<3;j++)annulus[j].push(c[j])
    }
    function correlation(samples){let x=0,y=0,xx=0,yy=0,xy=0;for(const [a,b] of samples){x+=a;y+=b;xx+=a*a;yy+=b*b;xy+=a*b}const n=samples.length;return (xy-x*y/n)/Math.sqrt((xx-x*x/n)*(yy-y*y/n))}
    const {createAnatomy}=await import('/anatomy.js'),anatomy=createAnatomy(T,{seed:9217}),lash=anatomy.group.getObjectByName('Upper cilia, staggered follicles')
    e.setOcclusion({upperLashes:lash});const cast=paint(0,4.3,key),state=e.getStats(),mask=e.group.children[0].material.uniforms.uLashShadow.value.image.data
    const open=mask.slice();anatomy.setPose({blink:.72});await new Promise(resolve=>setTimeout(resolve,35));paint(0,4.3,key)
    const latest=e.getStats();let maskShift=0;for(let i=0;i<mask.length;i++)maskShift+=Math.abs(mask[i]-open[i]);maskShift/=mask.length
    e.setOcclusion({upperLashes:null});paint(0,4.3,key);anatomy.dispose()
    return {renderer:info?gl.getParameter(info.UNMASKED_RENDERER_WEBGL):'unknown',draws:e.getStats().draws,
      anglePixelMAE:delta(original,side),pupilPixelMAE:delta(original,large),lightPixelMAE:delta(original,relit),softboxRollPixelMAE:delta(original,rolled),pupilRGB:rgb(261,261),irisRGB:rgb(396,260),
      irisMedianRGB:annulus.map(values=>values.sort((a,b)=>a-b)[Math.floor(values.length/2)]),dilationDetailCorrelation:correlation(pairs[0]),fixedRadiusCorrelation:correlation(pairs[1]),
      actualUpperLashes:state.lashShadowStrands,lashAtlasUpdates:latest.lashShadowUpdates,isolatedLashShadowPixelMAE:delta(original,cast),lashAtlasBlinkMAE:maskShift}
  },radii)
  if(errors.length||Math.min(gpu.anglePixelMAE,gpu.pupilPixelMAE,gpu.lightPixelMAE)<.3||gpu.dilationDetailCorrelation<=gpu.fixedRadiusCorrelation+.12)fail(JSON.stringify({errors,gpu}))
  if(shaderWarnings.some(w=>w.includes('X3595'))||gpu.lashAtlasUpdates<2||gpu.isolatedLashShadowPixelMAE<=0||gpu.lashAtlasBlinkMAE<.3||gpu.softboxRollPixelMAE<.05)fail(JSON.stringify({shaderWarnings,gpu}))
  await page.screenshot({path:path.join(root,'evidence/ocular-optics-probe.png')})
  const report={cpu,gpu,errors,shaderWarnings,scope:'Isolated optical cap, procedural structure, upper-lash shadow and numerical ray checks. Image differences are physical-response checks, not realism scores.'}
  await writeFile(path.join(root,'evidence/ocular-optics-probe.json'),JSON.stringify(report,null,2));console.log(JSON.stringify({depth,mag,suspendedSamples,gpu}))
}finally{await browser.close()}
