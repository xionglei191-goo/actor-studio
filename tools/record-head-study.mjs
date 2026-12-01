import assert from 'node:assert/strict'
import {readFile,writeFile,copyFile,mkdir,readdir} from 'node:fs/promises'
import {createHash} from 'node:crypto'
const out='evidence/eyelid-v5/head-study',base='assets/private/ten24-head'
const json=async p=>JSON.parse(await readFile(p,'utf8'))
const hash=async p=>{const b=await readFile(p);return{bytes:b.length,sha256:createHash('sha256').update(b).digest('hex')}}
const capture=await json(out+'/fitted-check.json'),measurement=await json(out+'/render-identity-check.json')
assert.equal(capture.errors.length,0);assert.equal(capture.glError,0);assert.equal(capture.contextLost,false)
assert(measurement.cameraMatrixMaximumDifference<1e-7)
assert.equal(measurement.renderSHA256,(await hash(out+'/fitted-reference.png')).sha256)
const inputs={}
for(const [url,data] of Object.entries(capture.resources)){
 const p=url.startsWith('/web/')?url.slice(1):base+url.slice('/assets'.length)
 inputs[p]=await hash(p);assert.equal(inputs[p].sha256,data.sha256);assert.equal(data.status,200)
}
for(const p of ['runtime/head_study_server.py','web/head-study.js','web/head-study.html','web/head-study.css','web/head-study.bundle.js',
 'tools/build-private-head.py','tools/fit-scanned-head.py','tools/fit-private-hair.py','tools/calibrate-identity-color.py',
 'tools/check-identity-render.py','tools/capture-private-head.mjs',base+'/runtime/identity-hair.json',base+'/source-manifest.json'])inputs[p]=await hash(p)
for(const p of ['web/head-study.html','web/head-study.css','web/head-study.js','web/head-study.bundle.js','runtime/head_study_server.py']){
 const dest=out+'/runtime/'+p;await mkdir(dest.slice(0,dest.lastIndexOf('/')),{recursive:true});await copyFile(p,dest)
}
const artifacts={}
async function collect(dir){for(const e of await readdir(dir,{withFileTypes:true})){
 const p=dir+'/'+e.name;if(e.isDirectory())await collect(p);else if(e.name!=='release.json')artifacts[p]=await hash(p)
}}
await collect(out)
await writeFile(out+'/release.json',JSON.stringify({date:new Date().toISOString(),scope:'Private local static identity and material candidate, not the production animated actor.',
 entry:'http://127.0.0.1:8766/?identity=fitted&view=reference',functionalStatus:'rendered and camera/asset checked',visualStatus:'Not accepted as realistic identity; donor depth and hard hair-shell crease remain.',
 inputs,artifacts,measurement},null,2)+'\n')
console.log(JSON.stringify({inputs:Object.keys(inputs).length,artifacts:Object.keys(artifacts).length,scope:'static private candidate'}))
