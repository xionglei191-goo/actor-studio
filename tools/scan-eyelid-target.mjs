// Export the lab's posed skin as the registration target, without loading the page.
import fs from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {createHash} from 'node:crypto'
import * as THREE from 'three'
import {Document,NodeIO} from '@gltf-transform/core'

const dest=path.resolve(process.argv[2]??'.cache/eyelid-v4')
await fs.mkdir(dest,{recursive:true})
const root=fileURLToPath(new URL('../',import.meta.url))
const archive=path.join(root,'.cache/eyelid-v3/source/ocular/anatomy.js')
const location=process.argv[3]?path.resolve(process.argv[3]):
  await fs.access(archive).then(()=>archive,()=>path.join(root,'web/ocular/anatomy.js'))
const {createAnatomy}=await import(pathToFileURL(location).href)
const anatomy=createAnatomy(THREE,{seed:9217,side:'left'})
anatomy.setPose({blink:1,gazePitch:0,gazeYaw:0})
const doc=new Document(), buffer=doc.createBuffer(), scene=doc.createScene('Left eye in closure')
for(const mesh of anatomy.group.children){
  if(!/^(Upper eyelid,|Lower eyelid,|Upper palpebral margin|Lower palpebral margin)/.test(mesh.name))continue
  const g=mesh.geometry, pos=new Float32Array(g.getAttribute('position').array).map(mm=>mm*.001)
  const normal=new Float32Array(g.getAttribute('normal').array)
  const attribute=(array,type)=>doc.createAccessor().setArray(array).setType(type).setBuffer(buffer)
  const primitive=doc.createPrimitive().setAttribute('POSITION',attribute(pos,'VEC3'))
    .setAttribute('NORMAL',attribute(normal,'VEC3')).setIndices(attribute(new Uint32Array(g.index.array),'SCALAR'))
  scene.addChild(doc.createNode(mesh.name).setMesh(doc.createMesh(mesh.name).addPrimitive(primitive)))
}
const hash=createHash('sha256').update(await fs.readFile(location)).digest('hex')
const info={source:path.relative(root,location).split(path.sep).join('/'),sha256:hash,seed:9217,blink:1,gaze:[0,0],
  gltfLengthUnit:'metre',profileUnit:'millimetre',seam:anatomy.getLidProfile(129).map(({x,upper})=>[x,upper])}
await new NodeIO().write(path.join(dest,'target-v3.glb'),doc)
await fs.writeFile(path.join(dest,'target-v3.json'),JSON.stringify(info,null,2))
anatomy.dispose()
