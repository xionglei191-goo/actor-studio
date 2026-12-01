import assert from 'node:assert/strict'
import fs from 'node:fs'
import * as THREE from 'three'
import {bindRespiratorySurface,bindScanNasalSurface} from '../web/respiratory-surface.js'
import {createAffectiveEngineV9} from '../web/v9/affect-muscles-v9.js'

function meshFromGLB(file, name){
  const data=fs.readFileSync(file), jsonBytes=data.readUInt32LE(12)
  const model=JSON.parse(data.subarray(20,20+jsonBytes).toString())
  const node=model.nodes.find(n=>n.name===name&&n.mesh!==undefined)
  const primitive=model.meshes[node?.mesh??model.meshes.findIndex(m=>m.name===name)].primitives[0]
  const accessor=model.accessors[primitive.attributes.POSITION], view=model.bufferViews[accessor.bufferView]
  const start=28+jsonBytes+(view.byteOffset??0)+(accessor.byteOffset??0)
  const positions=new Float32Array(accessor.count*3)
  for(let i=0;i<accessor.count;i++)
    for(let j=0;j<3;j++)positions[3*i+j]=data.readFloatLE(start+i*(view.byteStride??12)+j*4)
  const geom=new THREE.BufferGeometry()
  geom.setAttribute('position',new THREE.BufferAttribute(positions,3))
  const mesh=new THREE.Mesh(geom)
  mesh.name=name
  return mesh
}

function extent(mesh, channel, matrix){
  const slot=mesh.morphTargetDictionary[channel], delta=mesh.geometry.morphAttributes.position[slot]
  const dir=new THREE.Vector3()
  let vertices=0,peak=0
  for(let i=0;i<delta.count;i++){
    dir.fromBufferAttribute(delta,i).applyMatrix3(matrix)
    const amount=dir.length()*mesh.morphTargetInfluences[slot]
    if(amount!==0)vertices++
    peak=Math.max(peak,Math.abs(amount))
  }
  assert(vertices>0)
  return {vertices,peak_mm:peak}
}

const scene=new THREE.Group(), file='assets/detailed-actor.glb'
const skin=meshFromGLB(file,'DH_Skin'),suit=meshFromGLB(file,'DH_Suit')
scene.add(skin,suit)
const mouth=JSON.parse(fs.readFileSync('assets/detail/metadata.json')).targets.mouth
const drive=bindRespiratorySurface(scene,mouth)
drive({nasal_inhale:1,breath_volume:1})
const metresToMm=new THREE.Matrix3().set(1000,0,0,0,1000,0,0,0,1000)
const result={detail_ala:extent(skin,'nasal_inhale',metresToMm),detail_jacket:extent(suit,'breath_volume',metresToMm)}
assert(result.detail_ala.peak_mm<=.51)
assert(result.detail_jacket.peak_mm<=1.55)

const scan='assets/private/ten24-head/runtime/v8'
const head=meshFromGLB(scan+'/identity-fitted-head.glb','Head')
const matrix=JSON.parse(fs.readFileSync(scan+'/face/face-fields.json')).headMatrix
const scanDrive=bindScanNasalSurface(head,matrix)
scanDrive(1)
result.scan_ala=extent(head,'nasal_inhale',new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().set(...matrix.flat())))
assert(result.scan_ala.peak_mm>.25 && result.scan_ala.peak_mm<=.51)
scanDrive(0)
assert.equal(head.morphTargetInfluences[head.morphTargetDictionary.nasal_inhale],0)
const recipe=JSON.parse(fs.readFileSync('assets/v9/web-pack/v9-field-meta.json'))
const engine=createAffectiveEngineV9(recipe.muscle_names,recipe.muscle_tau_act,recipe.muscle_tau_rel)
const faceNames=JSON.parse(fs.readFileSync('assets/rig.json')).face
const native=new Float32Array(46),face=new Float32Array(51)
native[43]=.35;face[faceNames.indexOf('jawOpen')]=.12;face[faceNames.indexOf('mouthClose')]=.19
const appraisal=engine.appraisalFromPlan(null)
for(let k=0;k<20;k++)engine.step(1/60,{appraisal,nativeV9:native})
result.native_jaw_before_contact_rad=engine.step(1/60,{appraisal,nativeV9:native}).tmj[0]
result.native_jaw_at_contact_rad=engine.step(1/60,{appraisal,nativeV9:native,face51:face,faceNames,speechRefined:true,bilabialSeal:.8}).tmj[0]
assert(result.native_jaw_before_contact_rad>.3 && result.native_jaw_at_contact_rad<.05401)
console.log(JSON.stringify(result,null,2))
