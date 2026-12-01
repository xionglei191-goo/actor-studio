import * as THREE from 'three'
import {bindRespiratorySurface} from './respiratory-surface.js'
import {bindEyeOptics} from './eye-optics.js'
import {attachOcularModule} from './ocular/actor-bridge.js'

export async function loadDetailedActor(group) {
  const response = await fetch('/assets/detail/metadata.json')
  if (!response.ok) throw new Error('精细模型的部位信息尚未就绪')
  const metadata = await response.json()
  const surfaces = []
  const seen = new Set()
  group.traverse(object => {
    if (!object.isMesh) return
    const materials = Array.isArray(object.material) ? object.material : [object.material]
    for (const material of materials) {
      if (seen.has(material)) continue
      seen.add(material)
      surfaces.push({
        material,
        normalMap: material.normalMap,
        bumpMap: material.bumpMap,
        displacementScale: material.displacementScale || 0,
      })
    }
  })
  const view = { metadata, surfaces, optics:bindEyeOptics(group,metadata), graph: null, graphError: null, graphEnabled: true, previous: null }
  view.driveBreath=bindRespiratorySurface(group,metadata.targets.mouth)
  view.ocular=attachOcularModule(group,view.optics)
  try {
    // The exported decoder and weights are versioned with the actual mesh.
    const moduleUrl = '/assets/detail-graph/decoder.mjs'
    const { loadDetailGraph, bindDetailGraph } = await import(/* @vite-ignore */ moduleUrl)
    const model = await loadDetailGraph('/assets/detail-graph/')
    view.graph = bindDetailGraph(group, model)
  } catch (error) {
    view.graphError = String(error.message || error)
  }
  return view
}

export function applyDetailedFace(view, face, dt = 1 / 30, bioframe = null) {
  view?.driveBreath(bioframe?.l0_affect)
  if (!view?.graph) return
  if (view.graphEnabled) {
    view.graph.apply(face, { previous: view.previous, dt, bilabialSeal: bioframe?.l3_organs?.bilabial_seal })
    view.previous = Float32Array.from(face)
  } else {
    view.graph.reset()
    view.previous = null
  }
}

export function resetDetailedFace(view) {
  view?.driveBreath(null)
  view?.graph?.reset()
  if (view) view.previous = null
}

export function detailedCamera(view, focus, aspect) {
  const targets = view.metadata.targets
  const target = new THREE.Vector3().fromArray(targets[focus] || targets.head)
  const sizes = { head: [.29, .27], eyes: [.10, .135], leftEye:[.038,.046], mouth: [.085, .105], bust: [.88, .68] }
  const [height, width] = sizes[focus] || sizes.head
  return { target, span: Math.max(height, width / aspect) }
}

export function setMicroSurface(view, enabled) {
  for (const entry of view?.surfaces || []) {
    entry.material.normalMap = enabled ? entry.normalMap : null
    entry.material.bumpMap = enabled ? entry.bumpMap : null
    entry.material.displacementScale = enabled ? entry.displacementScale : 0
    entry.material.needsUpdate = true
  }
}

export function setWireframe(view, enabled) {
  for (const { material } of view?.surfaces || []) {
    material.wireframe = enabled
    material.needsUpdate = true
  }
  for (const eye of view?.optics?.eyes || []) eye.material.wireframe=enabled
}
