import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import fs from 'node:fs/promises'
import path from 'node:path'
import {gunzipSync} from 'node:zlib'
import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {attachScanEyelidsV6} from '../web/ocular/scan-eyelids-v6.js'

const dir=path.resolve('assets/private/ten24-head/runtime'),out=path.resolve('.cache/scan-eyelids-v6')
const meta=JSON.parse(await fs.readFile(path.join(dir,'scan-eyelids-v6.json')))
const raw=await fs.readFile(path.join(dir,'identity-fitted-head.glb')),data=await fs.readFile(path.join(dir,meta.file))
const digest=a=>createHash('sha256').update(a).digest('hex'),buffer=a=>a.buffer.slice(a.byteOffset,a.byteOffset+a.byteLength)
assert.equal(digest(raw),meta.sourceSHA256);assert.equal(digest(data),meta.dataSHA256)
const model=(await new GLTFLoader().parseAsync(buffer(raw),'')).scene,head=model.getObjectByName('Head')
const rig=await attachScanEyelidsV6(T,model,{metadata:meta,buffer:buffer(gunzipSync(data)),sourceSHA256:digest(raw)})
const xyz=head.geometry.attributes.position,rest=xyz.array.slice(),norm=head.geometry.attributes.normal,n0=norm.array.slice()
const uv=head.geometry.attributes.uv,index=head.geometry.index,idx=digest(index.array),uvhash=digest(uv.array)
const objectAt=which=>model.children.find(o=>o.name.startsWith('Realtime')&&o.name.endsWith(which))
const eye=objectAt('Left'),baseEye=eye.matrix.clone(),owned=new Set(rig.headIndices)
rig.setPose({blinkLeft:1,blinkRight:0})
let maximum=0,peak=-1,untouched=0
for(let i=0;i<xyz.count;i++){
 const d=Math.hypot(xyz.getX(i)-rest[3*i],xyz.getY(i)-rest[3*i+1],xyz.getZ(i)-rest[3*i+2])
 if(!owned.has(i)&&d!==0)untouched++
 if(d>maximum){maximum=d;peak=i}
}
assert.equal(untouched,0);assert(peak>=0)
const right=meta.meshes.find(r=>r.mesh==='Head'&&r.side==='Right'),decoded=gunzipSync(data)
const rightIds=new Uint32Array(buffer(decoded),right.indicesOffset,right.count)
for(const i of rightIds)assert.equal(xyz.getZ(i),rest[3*i+2])
rig.setPose({blink:0,gazeYaw:.4,gazePitch:-.28})
assert(baseEye.elements.some((v,i)=>Math.abs(v-eye.matrix.elements[i])>.0001))
rig.setPose({blink:0})
assert.equal(digest(xyz.array),digest(rest));assert.equal(digest(norm.array),digest(n0))
assert.deepEqual(eye.matrix.elements,baseEye.elements)

rig.beginFrame()
const faceEdit=Math.fround(rest[3*peak]+.00012)
xyz.setX(peak,faceEdit)
rig.apply({blink:.85,gazePitch:.23});rig.beginFrame()
assert.equal(xyz.getX(peak),faceEdit)
xyz.setX(peak,rest[3*peak]);rig.apply({})
assert.equal(digest(xyz.array),digest(rest))

const elapsed=[]
for(let i=0;i<60;i++){
 const pose={blinkLeft:.5+.5*Math.sin(.11*i),blinkRight:.5+.5*Math.sin(.11*i+.2),
   gazeYaw:.28*Math.sin(.13*i),gazePitch:.28*Math.sin(.10*i)}
 const start=performance.now();rig.setPose(pose);if(i>=10)elapsed.push(performance.now()-start)
}
rig.dispose()
assert.equal(digest(xyz.array),digest(rest));assert.equal(digest(norm.array),digest(n0))
assert.equal(idx,digest(index.array));assert.equal(uvhash,digest(uv.array))
const scale=new T.Vector3();head.getWorldScale(scale);elapsed.sort((a,b)=>a-b)
const report={fitted:digest(raw),binding:digest(data),headVertices:xyz.count,affectedHeadVertices:owned.size,
  originalIndexAndUVPreserved:true,coordinatesAndNormalsRestoreExactly:true,externalFaceContributionRestoresExactly:true,
  otherHeadVerticesChanged:untouched,independentLeftClosurePassed:true,maximumLeftDisplacementMm:maximum*scale.x,
  fullRigCpuMs:{median:elapsed[25],p95:elapsed[47],scope:'Node V8, two native eyes, 50 changing poses after warmup; no GPU or facial expressions.'},
  closedGeometryChecks:meta.geometryChecks}
await fs.mkdir(out,{recursive:true});await fs.writeFile(path.join(out,'rig-check.json'),JSON.stringify(report,null,2))
console.log(JSON.stringify({...report,closedGeometryChecks:undefined},null,2))
