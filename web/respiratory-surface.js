import {Float32BufferAttribute,Matrix4} from 'three'

// Compact, smooth support in rest-mesh metres. Weights are built once per actor.
function bump(x) {
  if (Math.abs(x) >= 1) return 0
  const t = 1 - x * x
  return t * t
}

function bindMorph(mesh, channel, field) {
  if (!mesh?.geometry) return
  const existing = mesh.morphTargetDictionary?.[channel]
  if (existing !== undefined) return {mesh, slot: existing, channel}
  const geom = mesh.geometry, pos = geom.attributes.position
  const delta = new Float32Array(pos.count * 3)
  for (let i = 0; i < pos.count; i++) {
    const offset = field(pos.getX(i), pos.getY(i), pos.getZ(i))
    if (offset) delta.set(offset, 3 * i)
  }
  if (!delta.some(Boolean)) return
  const attributes = geom.morphAttributes
  attributes.position ??= []
  const slot = attributes.position.length
  if (slot && !geom.morphTargetsRelative) throw Error('Respiration requires relative morph targets')
  geom.morphTargetsRelative = true
  const morph = new Float32BufferAttribute(delta, 3)
  morph.name = channel
  attributes.position.push(morph)
  if (attributes.normal?.length) attributes.normal.push(new Float32BufferAttribute(new Float32Array(delta.length), 3))
  mesh.morphTargetInfluences ??= []
  mesh.morphTargetDictionary ??= {}
  mesh.morphTargetDictionary[channel] = slot
  mesh.morphTargetInfluences[slot] = 0
  return { mesh, slot, channel }
}

export function bindRespiratorySurface(group, mouth) {
  const drives = []
  function bind(name, channel, field) {
    const drive = bindMorph(group.getObjectByName(name), channel, field)
    if (drive) drives.push(drive)
  }
  bind('DH_Skin', 'nasal_inhale', (x, y, z) => {
    const dx = x - mouth[0]
    const weight = bump((Math.abs(dx) - .015) / .010) * bump((y - mouth[1] - .024) / .010)
      * bump((z - mouth[2] + .001) / .016)
    return weight ? [Math.sign(dx) * weight * .00048, weight * .00009, weight * .00010] : null
  })
  bind('DH_Suit', 'breath_volume', (x, y, z) => {
    const weight = bump(x / .17) * bump((y - 1.15) / .14) * bump((z - .125) / .11)
    return weight ? [x * .004 * weight, weight * .0006, weight * .003] : null
  })
  return affect => {
    for (const { mesh, slot, channel } of drives) {
      const value = affect?.[channel] ?? (channel === 'breath_volume' ? .50 : 0)
      mesh.morphTargetInfluences[slot] = channel === 'breath_volume' ? value - .50 : value
    }
  }
}

export function bindScanNasalSurface(mesh, headMatrix) {
  const m = new Matrix4().set(...headMatrix.flat())
  const world = m.elements, inverse = m.clone().invert().elements
  // Rest landmarks in the v8 scan's measured millimetre frame (physics/muscle_atlas.py).
  const drive = bindMorph(mesh, 'nasal_inhale', (x,y,z) => {
    const sx = world[0]*x + world[4]*y + world[8]*z + world[12]
    const sy = world[1]*x + world[5]*y + world[9]*z + world[13]
    const sz = world[2]*x + world[6]*y + world[10]*z + world[14]
    const w = bump((Math.abs(sx)-15)/11) * bump((sy+39)/9) * bump((sz-39)/13)
    if (!w) return null
    const dx = Math.sign(sx)*.48*w, dy = .09*w, dz = .10*w
    return [inverse[0]*dx+inverse[4]*dy+inverse[8]*dz,
            inverse[1]*dx+inverse[5]*dy+inverse[9]*dz,
            inverse[2]*dx+inverse[6]*dy+inverse[10]*dz]
  })
  return value => { if (drive) mesh.morphTargetInfluences[drive.slot] = value ?? 0 }
}
