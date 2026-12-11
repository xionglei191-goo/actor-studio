import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { createRequire } from 'node:module'

const root = fileURLToPath(new URL('../', import.meta.url))
const require = createRequire(import.meta.url)
if (process.argv.includes('--if-installed')) {
  // A production-only npm install uses the checked-in browser modules.
  try { require.resolve('esbuild') } catch (error) {
    if (error.code !== 'MODULE_NOT_FOUND') throw error
    process.exit(0)
  }
}
const { build } = await import('esbuild')
const entries = ['studio', 'eye-lab', 'head-stage-v6', 'head-study']
const target = process.argv[2] === '--if-installed' ? undefined : process.argv[2]
if (target && !entries.includes(target)) throw new Error(`Unknown web entry: ${target}`)

async function publish(file, bytes) {
  try {
    if ((await readFile(file)).equals(bytes)) return
  } catch (error) {
    if (error.code !== 'ENOENT') throw error
  }
  await mkdir(path.dirname(file), { recursive: true })
  const temporary = file + '.' + process.pid + '.tmp'
  try {
    await writeFile(temporary, bytes)
    await rename(temporary, file)
  } finally {
    await rm(temporary, { force: true })
  }
}

const { metafile, outputFiles } = await build({
  absWorkingDir: root,
  entryPoints: (target ? [target] : entries).map(name => `web/${name}.js`),
  entryNames: '[name].bundle',
  outdir: 'web',
  format: 'esm',
  bundle: true,
  metafile: true,
  write: false,
})

// Use the browser distribution shipped by the locked Three.js package.
// The two preview servers allow only modules actually used by their entry.
const vendor = 'node_modules/three/'
const vendorFiles = new Set(['LICENSE'])
const artifacts = new Map()
for (const output of outputFiles) {
  const name = path.basename(output.path, '.bundle.js')
  const { inputs } = metafile.outputs[`web/${name}.bundle.js`]
  const entry = { sha256: createHash('sha256').update(output.contents).digest('hex') }
  const modules = []
  for (const input of Object.keys(inputs)) {
    if (input.startsWith(vendor)) {
      const file = input.slice(vendor.length).replace(/^build\/(three\.(?:core|module))\.js$/, 'build/$1.min.js')
      vendorFiles.add(file)
      modules.push('vendor/three/' + file)
    } else if (input.startsWith('web/')) {
      modules.push(input.slice('web/'.length))
    } else {
      throw new Error(`No offline browser mapping for ${input}`)
    }
  }
  if (name === 'head-stage-v6' || name === 'head-study') entry.modules = modules.sort()
  artifacts.set(output.path, output.contents)
  artifacts.set(path.join(root, `web/vendor/${name}.json`), Buffer.from(JSON.stringify(entry, null, 2) + '\n'))
}
for (const file of vendorFiles) {
  await publish(path.join(root, 'web/vendor/three', file), await readFile(path.join(root, vendor, file)))
}
for (const [file, bytes] of artifacts) await publish(file, bytes)
