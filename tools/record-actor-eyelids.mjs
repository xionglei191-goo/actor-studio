import assert from 'node:assert/strict'
import {readFile,writeFile,mkdir,copyFile,readdir} from 'node:fs/promises'
import {createHash} from 'node:crypto'
const out='evidence/eyelid-v5/actor-runtime',study='evidence/eyelid-v5/actor-graft'
const json=async p=>JSON.parse(await readFile(p,'utf8'))
const digest=async p=>{const b=await readFile(p);return{bytes:b.length,sha256:createHash('sha256').update(b).digest('hex')}}
const runtime=await json(out+'/detail-player.json'),graft=await json(study+'/check.json')
assert.equal(runtime.passed,true);assert(Object.values(graft.integrationPass).every(Boolean))
for(const [file,sha] of Object.entries(runtime.sourceSHA256))assert.equal((await digest(file)).sha256,sha,'Changed after runtime verification: '+file)
for(const [name,sha] of Object.entries(graft.sourceHashes))assert.equal((await digest('web/ocular/'+name+'.js')).sha256,sha)
for(const file of ['web/index.html','web/studio.js','web/studio.bundle.js','web/ocular/actor-lid-bridge-v5.js','web/ocular/lid-sheet-v5.js']){
 const dest=out+'/runtime/'+file;await mkdir(dest.slice(0,dest.lastIndexOf('/')),{recursive:true});await copyFile(file,dest)
}
const artifacts={}
async function collect(folder){for(const e of await readdir(folder,{withFileTypes:true})){
 const p=folder+'/'+e.name;if(e.isDirectory())await collect(p);else if(e.name!=='release.json')artifacts[p]=await digest(p)
}}
await collect(out);await collect(study)
const report={date:new Date().toISOString(),scope:'Complete existing actor with continuous eyelids, original facial decoder and speech playback.',
 entry:'http://127.0.0.1:8764/?view=detail',bundle:await digest('web/studio.bundle.js'),originalGLB:await digest('assets/detailed-actor.glb'),
 tests:runtime.checks,playback:runtime.playback,integrationPass:graft.integrationPass,artifacts,
 limitations:['Visible sub-brow tonal bands and medial colour mismatch remain.','The original whole-face material and hair remain coarse.','The geometry cache samples one continuous mechanical deformation function; it is not a newly trained emotional controller.']}
await writeFile(out+'/release.json',JSON.stringify(report,null,2)+'\n')
const source=await json('source-manifest.json');source.actorEyelids={release:out+'/release.json',entry:report.entry,bundle:report.bundle.sha256}
await writeFile('source-manifest.json',JSON.stringify(source,null,2)+'\n')
console.log(JSON.stringify({entry:report.entry,bundle:report.bundle,artifacts:Object.keys(artifacts).length,playback:report.playback.seconds,underruns:report.playback.underruns}))
