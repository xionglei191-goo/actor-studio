import { createHash } from 'node:crypto'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'

export const entryFiles = ['eye-lab.html', 'eye-lab.css', 'eye-lab.bundle.js']
export const eyelidVersions = Object.freeze(['v1', 'v2', 'v3', 'v4', 'v5'])
export const currentEyelidVersion = eyelidVersions.at(-1)
export const previousEyelidVersion = version => eyelidVersions[Math.max(0, eyelidVersions.indexOf(version) - 1)]
export function requireWritableEyelidOutput(root, output) {
  const parts = path.relative(path.join(root, 'evidence'), path.resolve(output)).split(path.sep)
  if (eyelidVersions.slice(0, -1).some(version => parts[0]?.toLowerCase() === 'eyelid-' + version)) {
    throw Error('Frozen eyelid evidence is read-only: ' + parts[0])
  }
}
export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex')
const types = { html: 'text/html', css: 'text/css', js: 'text/javascript' }
const manifestName = 'asset-manifest.json'

function localPath(directory, relative) {
  const file = path.resolve(directory, relative)
  const check = path.relative(directory, file)
  if (!check || check.startsWith('..') || path.isAbsolute(check)) throw Error('Unexpected archive path: ' + relative)
  return file
}

async function previousManifest(directory) {
  try { return JSON.parse(await readFile(path.join(directory, manifestName), 'utf8')) }
  catch (error) { if (error.code === 'ENOENT') return { assets: {}, provenance: {} }; throw error }
}

async function provenanceFiles(sourceRoot, relative = '') {
  const items = await readdir(path.join(sourceRoot, relative), { withFileTypes: true })
  const files = await Promise.all(items.map(entry => {
    const file = path.posix.join(relative, entry.name)
    if (entry.isDirectory()) return provenanceFiles(sourceRoot, file)
    return entry.isFile() && /licen[cs]e|legalcode|attribution|credits|source|provenance|notice|readme/i.test(entry.name)
      && /\.(?:txt|md|json|ya?ml)$/i.test(entry.name) ? [file] : []
  }))
  return files.flat().sort()
}

async function copyProvenance(directory, { sourceRoot, urlPrefix }) {
  const provenance = {}
  for (const relative of await provenanceFiles(sourceRoot)) {
    const bytes = await readFile(localPath(sourceRoot, relative)), file = path.posix.join(urlPrefix, relative)
    const output = localPath(directory, file)
    await mkdir(path.dirname(output), { recursive: true })
    await writeFile(output, bytes)
    provenance[file] = { file, bytes: bytes.length, sha256: sha256(bytes) }
  }
  return provenance
}

// New recordings fetch the real same-origin assets once. Replays fulfill texture
// requests only from bytes that match the archived manifest, including query keys.
export async function openArchivedLab(page, directory, labUrl, { recordAssets = false, provenanceSource } = {}) {
  const base = new URL(labUrl), entries = Object.fromEntries(await Promise.all(entryFiles.map(async file =>
    [file, await readFile(path.join(directory, file))])))
  const accepted = recordAssets ? { assets: {}, provenance: {} } : await previousManifest(directory)
  const expected = accepted.assets
  const assets = {}, pending = new Map(), errors = [], otherRequests = new Set()

  async function assetFor(route, url, key) {
    let bytes, info
    if (recordAssets) {
      const response = await route.fetch()
      try {
        if (!response.ok()) throw Error('HTTP ' + response.status() + ' for ' + key)
        bytes = await response.body()
        let file = decodeURIComponent(url.pathname.slice(1))
        if (url.search) { const ext = path.posix.extname(file); file = file.slice(0, ext ? -ext.length : undefined) + '-' + sha256(url.search).slice(0, 12) + ext }
        const destination = localPath(directory, file)
        await mkdir(path.dirname(destination), { recursive: true })
        await writeFile(destination, bytes)
        info = { file, bytes: bytes.length, sha256: sha256(bytes), contentType: response.headers()['content-type'] || 'application/octet-stream' }
      } finally { await response.dispose() }
    } else {
      info = expected[key]
      if (!info) throw Error('An asset is missing from the frozen manifest: ' + key)
      bytes = await readFile(localPath(directory, info.file))
      if (sha256(bytes) !== info.sha256 || bytes.length !== info.bytes) throw Error('Archived asset hash mismatch: ' + key)
    }
    assets[key] = info
    return { bytes, info }
  }

  page.on('request', request => {
    const u = new URL(request.url())
    if (u.origin === base.origin && !entryFiles.includes(path.posix.basename(u.pathname))
        && !u.pathname.startsWith('/assets/') && u.pathname !== '/favicon.ico') otherRequests.add(u.pathname + u.search)
  })
  await page.route('**/web/eye-lab*', async route => {
    const name = path.posix.basename(new URL(route.request().url()).pathname)
    if (!(name in entries)) return route.continue()
    await route.fulfill({ body: entries[name], contentType: types[name.split('.').at(-1)] })
  })
  await page.route('**/assets/**', async route => {
    const url = new URL(route.request().url()), key = url.pathname + url.search
    if (url.origin !== base.origin) return route.continue()
    try {
      if (!pending.has(key)) pending.set(key, assetFor(route, url, key))
      const { bytes, info } = await pending.get(key)
      await route.fulfill({ body: bytes, contentType: info.contentType })
    } catch (error) {
      errors.push(String(error))
      await route.abort()
    }
  })
  await page.addInitScript(() => {
    Object.defineProperty(window, 'eyeLab', { configurable: true, set(value) {
      Object.defineProperty(window, 'eyeLab', { configurable: true, writable: true, value })
      value?.setAutomation?.(true)
    } })
  })
  const loaded = page.waitForResponse(response => new URL(response.url()).pathname === '/web/eye-lab.bundle.js')
  await page.goto(labUrl, { waitUntil: 'networkidle' })
  const loadedBundleSha256 = sha256(await (await loaded).body())
  if (!recordAssets && accepted.bundleSha256 && accepted.bundleSha256 !== loadedBundleSha256) {
    throw Error('Texture manifest does not belong to this frozen bundle')
  }
  await page.waitForFunction(() => window.eyeLab?.ready, {}, { timeout: 60000 })
  await page.evaluate(() => window.eyeLab.setAutomation(true))
  async function finish() {
    await Promise.allSettled(pending.values())
    if (errors.length) throw Error(errors.join('\n'))
    if (otherRequests.size) throw Error('Unarchived local dependencies: ' + [...otherRequests].join(', '))
    const provenance = recordAssets && provenanceSource ? await copyProvenance(directory, provenanceSource) : (accepted.provenance || {})
    for (const [file, info] of Object.entries(provenance)) {
      const bytes = await readFile(localPath(directory, file))
      if (bytes.length !== info.bytes || sha256(bytes) !== info.sha256) throw Error('Archive provenance hash mismatch: ' + file)
    }
    const manifest = { bundleSha256: loadedBundleSha256, assets: Object.fromEntries(Object.entries(assets).sort(([a], [b]) => a.localeCompare(b))), provenance }
    if (recordAssets) await writeFile(path.join(directory, manifestName), JSON.stringify(manifest, null, 2) + '\n')
    else if (Object.keys(expected).some(key => !(key in assets))) throw Error('Replay did not request every archived asset')
    return manifest
  }
  return { loadedBundleSha256, finish }
}
