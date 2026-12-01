// Seal the current release only after its visual review. Earlier releases are verified in place.
import assert from 'node:assert/strict'
import {readFile, writeFile, readdir} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {currentEyelidVersion,eyelidVersions,previousEyelidVersion} from './eyelid-archive.mjs'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const version = process.argv[2] ?? currentEyelidVersion
if (!eyelidVersions.includes(version) || process.argv.length > 3) throw Error('Pass v5 to record, or v1/v2/v3/v4 to verify a frozen release.')
const previous = previousEyelidVersion(version)
const currentDir = 'evidence/eyelid-' + version
const baselineDir = 'evidence/eyelid-' + previous
const read = async file => JSON.parse(await readFile(path.join(root,file),'utf8'))
async function hash(file) {
  const bytes = await readFile(path.join(root,file))
  return {bytes:bytes.length, sha256:createHash('sha256').update(bytes).digest('hex')}
}
async function verifyFrozen() {
  const sealingDir = version === 'v1' ? 'evidence/eyelid-v2' : currentDir
  const accepted = await read(sealingDir + '/release.json')
  const entries = Object.entries(accepted.artifacts).filter(([file]) => file.startsWith(currentDir + '/'))
  assert(entries.length, 'Release does not identify any frozen files')
  for (const [file, expected] of entries) assert.deepEqual(await hash(file), expected, 'Changed frozen file: ' + file)
  const check = await read(currentDir + '/check.json')
  const signedBundle = version === 'v1' ? accepted.baselineBundle : accepted.currentBundle
  assert.equal(check.loadedBundleSha256, signedBundle.sha256)
  console.log(JSON.stringify({version, verified:entries.length, bundle:signedBundle.sha256}))
}

async function recordRelease() {
  const check = await read(currentDir + '/check.json'), video = await read(currentDir + '/video.json')
  const acceptedBaseline = await read(baselineDir + '/release.json')
  const archive = await read(currentDir + '/asset-manifest.json')
  const realtime = await read(currentDir + '/realtime-eye.json')
  const bundle = await hash('web/eye-lab.bundle.js'), baseline = await hash(baselineDir + '/eye-lab.bundle.js')
  assert.equal(check.version, version)
  assert.equal(check.comparisonBaseline, previous)
  assert.equal(video.current, version)
  assert.equal(video.previous, previous)
  assert.equal(acceptedBaseline.currentBundle.sha256, baseline.sha256)
  assert.deepEqual(await hash(baselineDir + '/blink.mp4'), acceptedBaseline.artifacts[baselineDir + '/blink.mp4'])
  assert.equal(video.files.previousMovieSha256, acceptedBaseline.artifacts[baselineDir + '/blink.mp4'].sha256)
  for (const failures of [check.failures,check.console,check.pageErrors,check.httpErrors,check.failedRequests,video.errors,realtime.errors]) {
    assert.equal(failures.length, 0, 'Unresolved validation errors')
  }
  for (const sha of [check.loadedBundleSha256,video.bundleSha256[version],realtime.bundleSha256,archive.bundleSha256]) {
    assert.equal(sha, bundle.sha256, 'Build/evidence mismatch')
  }
  assert.equal(video.bundleSha256[previous], baseline.sha256)
  assert.equal((await hash(currentDir + '/blink.mp4')).sha256, video.files.currentMovieSha256)
  assert.equal((await hash(currentDir + '/compare-blink.mp4')).sha256, video.files.comparisonSha256)
  assert.equal((await hash(currentDir + '/realtime-eye.mp4')).sha256, realtime.movieSha256)
  for (const [file,sha] of Object.entries(check.authoredSourceSha256)) {
    assert.equal((await hash(file)).sha256, sha, 'Source changed after review: ' + file)
  }
  assert.deepEqual(check.assets, archive, 'QA and the stored asset manifest differ')
  for (const recording of [video.resources, realtime.resources]) {
    assert.deepEqual(recording, archive, 'Video recorded with different asset bytes')
  }
  // Requested JSON is itself a runtime input. Check the live response file as well
  // as its archived copy, even when provenance includes a second entry for it.
  const files = new Set([...Object.keys(check.authoredSourceSha256),'web/eye-lab.html','web/eye-lab.css','web/eye-lab.bundle.js',
    'tools/check-eyelid.mjs','tools/export-eyelid.mjs','tools/record-eyelid-release.mjs','tools/check-skin-transport.mjs','tools/check-v4-skin.mjs',
    'tools/export-eye-motion.mjs','tools/eyelid-archive.mjs','tools/prepare-periocular-relief.py',
    'tools/measure-lid-sheet-v5.mjs','tools/check-lid-sheet-v5.mjs','tools/check-lid-sheet-material-v5.mjs','tools/plot-lid-sheet-v5.py',
    'README.md','项目进展记录.md','真人质感迭代记录.md','evidence/eyelid-improvement.md'])
  const requiredAssets = [
    ...Object.entries(archive.assets).map(([url,info]) => [decodeURIComponent(new URL(url,'http://localhost').pathname.slice(1)),info]),
    ...Object.entries(archive.provenance),
  ]
  for (const [source,info] of requiredAssets) {
    assert(source.startsWith('assets/') && !source.split('/').includes('..'), 'Invalid asset path')
    const expected = {bytes:info.bytes,sha256:info.sha256}
    assert.deepEqual(await hash(source),expected,'Live asset changed after validation: '+source)
    assert.deepEqual(await hash(currentDir+'/'+info.file),expected,'Changed archived asset: '+info.file)
    files.add(source)
  }
  async function addDirectory(dir) {
    for (const entry of await readdir(path.join(root,dir),{withFileTypes:true})) {
      const file = dir + '/' + entry.name
      // These are independently evolving whole-actor studies. Their artifacts
      // are not inputs to the ocular release and have their own provenance.
      if(dir===currentDir&&(entry.name==='head-study'||entry.name.startsWith('actor-')))continue
      if (entry.isDirectory()) await addDirectory(file)
      else if (entry.name !== 'release.json') files.add(file)
    }
  }
  await addDirectory(currentDir)
  for (const file of ['eye-lab.html','eye-lab.css','eye-lab.bundle.js','check.json','blink.mp4','asset-manifest.json','release.json']) files.add(baselineDir+'/'+file)
  const artifacts = {}
  for (const file of [...files].sort()) artifacts[file] = await hash(file)
  const now = new Date()
  const localDate = new Intl.DateTimeFormat('en-CA',{timeZone:'Asia/Shanghai',year:'numeric',month:'2-digit',day:'2-digit'}).format(now)
  const release = {
    schema:'eyelid.release.v1',version,previous,createdAt:now.toISOString(),localDate,
    entry:'http://127.0.0.1:8764/web/eye-lab.html?v=' + bundle.sha256.slice(0,8),
    scope:'Independent eye laboratory compared with the frozen '+previous+' camera and lighting protocol.',
    excludedStudies:['head-study','actor-*'],
    functionalStatus:'passed',visualStatus:'Reviewed against the archived previous build. See 真人质感迭代记录.md for the visual assessment.',
    baselineBundle:baseline,currentBundle:bundle,
    validation:{checks:check.tests.length,failures:check.failures,poseViews:Object.keys(check.shots).length,materialViews:Object.keys(check.material.current).length,
      protocolSha256:check.protocolSha256,eccentricClosure:check.eccentricClosure,gpu:check.gpu,latency:check.latency,requestedScan:check.requestedScan,video},
    artifacts,
  }
  const out = currentDir + '/release.json'
  await writeFile(path.join(root,out), JSON.stringify(release,null,2)+'\n')
  const manifest = await read('source-manifest.json')
  Object.assign(manifest.artifacts,artifacts,{[out]:await hash(out)})
  manifest.ocular.eyelidUpdate = {release:out,date:localDate,scope:release.scope,entry:release.entry}
  await writeFile(path.join(root,'source-manifest.json'),JSON.stringify(manifest,null,2)+'\n')
  console.log(JSON.stringify({entry:release.entry,checks:release.validation.checks,artifacts:Object.keys(artifacts).length,release:out},null,2))
}
if (version === currentEyelidVersion) await recordRelease()
else await verifyFrozen()
