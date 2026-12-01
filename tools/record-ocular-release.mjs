import {readFile,writeFile,readdir,stat} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const read=async name=>JSON.parse(await readFile(path.join(root,name),'utf8'))
const hash=async name=>{const bytes=await readFile(path.join(root,name));return {bytes:bytes.length,sha256:createHash('sha256').update(bytes).digest('hex')}}
const lab=await read('evidence/ocular-lab.json'),actor=await read('evidence/ocular-actor.json'),motion=await read('evidence/ocular-motion.json'),optics=await read('evidence/ocular-optics-probe.json')
if(lab.failures?.length||!actor.passed)throw Error('Final eye acceptance reports contain failures')
const asset=await hash('assets/detailed-actor.glb')
if(asset.sha256!=='51280e17bbd2f6e2a7419e8b8a7aadc592ba69de16635ffa9ea8726248c391a1')throw Error('The frozen v5 identity asset changed')
const names=['package.json','web/index.html','web/studio.js','web/studio.bundle.js','web/detail-view.js','web/eye-optics.js','README.md','项目进展记录.md','精细数字人实施计划.md','evidence/detail-player.json']
for(const dir of ['web/ocular','web','tools','evidence'])for(const name of await readdir(path.join(root,dir))){
  if((dir==='web/ocular'||dir==='web'&&name.startsWith('eye-lab.')||dir==='tools'&&/^(check-ocular|export-ocular|record-ocular)/.test(name)||dir==='evidence'&&(/^ocular-/.test(name)||/^detail-.*\.png$/.test(name)))&&name!=='ocular-release.json'){
    const rel=dir+'/'+name;if((await stat(path.join(root,rel))).isFile())names.push(rel)
  }
}
const artifacts={};for(const name of [...new Set(names)].sort())artifacts[name]=await hash(name)
const output={schema:'ocular.release.v1',createdAt:new Date().toISOString(),localDate:'2026-11-25',entry:'http://127.0.0.1:8764/web/eye-lab.html',actorEntry:'http://127.0.0.1:8764/?view=detail',
  functionalStatus:'passed',visualStatus:'Improved eye module reviewed at front, oblique, macro, closed and extreme gaze; photoreal reference parity is not yet accepted.',
  observations:['Independent eye has continuous lids, rotating-cornea contact, pupil light response, paired gaze and frozen thin-lens accumulation.',
    'Identity actor receives the new optical iris and shared camera gaze while keeping its v5 mesh and learned speech animation.',
    'Eye corners, hairs and skin still show procedural appearance. Existing actor eyelid closure, hair sheets and identity fitting remain unfinished.',
    'No emotional controller was trained in this release and no H3 weights were extracted.'],
  validation:{labChecks:lab.checks.length,labFailures:lab.failures,gpu:lab.gpu?.adapter,headlessFrameLatency:lab.headlessFrameLatency,actorChecks:actor.checks,movingHeadGaze:actor.movingHeadGaze,
    playback:{seconds:actor.playback.seconds,sourceFrames:actor.playback.frames,painted:actor.playback.painted,underruns:actor.playback.underruns},motionSchema:motion.schema,opticsPassed:optics.errors?.length===0&&optics.shaderWarnings?.length===0},
  frozenIdentityAsset:asset,artifacts}
await writeFile(path.join(root,'evidence/ocular-release.json'),JSON.stringify(output,null,2)+'\n')
const manifest=await read('source-manifest.json');manifest.artifacts??={};Object.assign(manifest.artifacts,artifacts);manifest.artifacts['evidence/ocular-release.json']=await hash('evidence/ocular-release.json')
manifest.ocular={referenceProject:'https://github.com/rock-biter/procedural-eye',referenceCommit:'42cb2cf50c166927f644fa98ecea30feb864c540',implementation:'Independent source, procedural geometry and generated structure/pigment maps; reference is methodological.',release:'evidence/ocular-release.json'}
await writeFile(path.join(root,'source-manifest.json'),JSON.stringify(manifest,null,2)+'\n')
console.log(JSON.stringify({artifacts:Object.keys(artifacts).length,labChecks:lab.checks.length,actorGaze:actor.movingHeadGaze,assetUnchanged:true},null,2))
