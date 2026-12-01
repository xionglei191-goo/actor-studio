/**
 * Phase 3 & 4 Browser Runtime: Real-Time 60 Hz Neural Soft-Tissue & Langer-Strain Field Driver (v9).
 *
 * Loads assets/v9/web-pack/ (hot-swappable between local 12K preview and Colab A100 70K production
 * weights with zero code changes!) and runs:
 *   1. Exact Rest-Zero Residual MLP (f(state_vec) - f(0)) in < 0.5 ms pure Float32 JS.
 *   2. Zero-centered SVD basis decode -> outer dermal 3D displacements (mm) + 2D Langer strain tensor.
 *   3. Exact lip-split barycentric skin transfer onto 91K v8 Head vertices (local mesh space),
 *      Brows shaft tracking, lower oral mucosa + connected-component Lower Teeth biphasic TMJ rigid motion.
 *   4. Streams dynamic per-vertex WebGL2 micro-element skin biophysics attributes (`v9Strain`, `v9Vascular`,
 *      `v9LangerDir`) directly into the upgraded skin shader for dynamic Langer wrinkles, pore stretching,
 *      and Beer-Lambert hemoglobin blush/pallor!
 */
import { createAffectiveEngineV9, tmjRigidMatrix4 } from './affect-muscles-v9.js'

const DTYPE_MAP = {
  '<f4': Float32Array,
  '<i2': Int16Array,
  '<u2': Uint16Array,
  '<u4': Uint32Array,
}

function silu(x) {
  return x / (1 + Math.exp(-x))
}

function denseAttr3(T, mesh, name) {
  const a = mesh.geometry.getAttribute(name)
  if (!a || a.itemSize !== 3) throw Error('Missing attribute ' + name + ' on ' + mesh.name)
  if (!a.isInterleavedBufferAttribute && a.array instanceof Float32Array) return a
  const arr = new Float32Array(a.count * 3)
  for (let i = 0; i < a.count; i++) arr.set([a.getX(i), a.getY(i), a.getZ(i)], 3 * i)
  const next = new T.BufferAttribute(arr, 3)
  mesh.geometry.setAttribute(name, next)
  return next
}

function matMul4(a, b, out = new Float32Array(16)) {
  // Column-major 4x4 multiply: out = a * b
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3]
    out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3
  }
  return out
}

function toColMajor4(rows4x4) {
  const m = new Float32Array(16)
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) m[c * 4 + r] = rows4x4[r][c]
  return m
}

export async function attachSoftTissueV9(T, model, { baseURL = '/v9-assets/' } = {}) {
  const metaResp = await fetch(baseURL + 'v9-field-meta.json')
  if (!metaResp.ok) throw Error('v9 web-pack meta not found (' + metaResp.status + ')')
  const meta = await metaResp.json()

  const binResp = await fetch(baseURL + meta.data_file)
  if (!binResp.ok) throw Error('v9 web-pack binary not found (' + binResp.status + ')')
  const buf = await binResp.arrayBuffer()
  const digest = await crypto.subtle.digest('SHA-256', buf)
  const hex = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('')
  if (hex !== meta.data_sha256) throw Error('v9 web-pack SHA-256 mismatch')

  const sec = {}
  for (const [k, s] of Object.entries(meta.sections)) {
    sec[k] = new DTYPE_MAP[s.dtype](buf, s.offset, s.count)
  }

  const headMesh = model.getObjectByName('Head')
  const browsMesh = model.getObjectByName('Brows')
  const teethMesh = model.getObjectByName('Teeth')
  const tongueMesh = model.getObjectByName('Tongue')
  if (!headMesh?.isMesh) throw Error('Head mesh missing for v9 driver')

  const headPos = denseAttr3(T, headMesh, 'position')
  const headRest = headPos.array.slice()
  const browPos = browsMesh?.isMesh ? denseAttr3(T, browsMesh, 'position') : null
  const browRest = browPos ? browPos.array.slice() : null
  const teethPos = teethMesh?.isMesh ? denseAttr3(T, teethMesh, 'position') : null
  const teethNrm = teethMesh?.isMesh ? denseAttr3(T, teethMesh, 'normal') : null
  const teethRest = teethPos ? teethPos.array.slice() : null
  const teethNrmRest = teethNrm ? teethNrm.array.slice() : null
  const tonguePos = tongueMesh?.isMesh ? denseAttr3(T, tongueMesh, 'position') : null
  const tongueNrm = tongueMesh?.isMesh ? denseAttr3(T, tongueMesh, 'normal') : null
  const tongueRest = tonguePos ? tonguePos.array.slice() : null
  const tongueNrmRest = tongueNrm ? tongueNrm.array.slice() : null

  const nHead = headPos.count
  const nSurf = meta.n_surf
  const cfg = meta.model_config
  const W = cfg.width, D = cfg.depth, Rd = cfg.disp_rank, Rs = cfg.strain_rank, IN = cfg.input_dim

  // Build static per-vertex vascular & Langer direction attributes + dynamic v9Strain attribute on Head
  const v9StrainArr = new Float32Array(nHead * 3)
  const v9VascArr = new Float32Array(nHead)
  const v9LangerArr = new Float32Array(nHead * 3)
  // Default Langer vector (+X) outside active facial patch
  for (let i = 0; i < nHead; i++) { v9LangerArr[3 * i] = 1; v9VascArr[i] = 0.14 }

  const bindIdx = sec.bind_v8_idx
  const bindVid = sec.bind_tri_vid
  const bindBary = sec.bind_bary_u16
  const bindBlend = sec.bind_blend_u16
  const nBind = bindIdx.length
  const inv65535 = 1 / 65535

  for (let i = 0; i < nBind; i++) {
    const hv = bindIdx[i]
    const v0 = bindVid[3 * i], v1 = bindVid[3 * i + 1], v2 = bindVid[3 * i + 2]
    const b0 = bindBary[3 * i] * inv65535, b1 = bindBary[3 * i + 1] * inv65535, b2 = bindBary[3 * i + 2] * inv65535
    const bl = bindBlend[i] * inv65535
    v9VascArr[hv] = 0.14 * (1 - bl) + (sec.surf_vascular[v0] * b0 + sec.surf_vascular[v1] * b1 + sec.surf_vascular[v2] * b2) * bl
    const lx = sec.surf_langer[3 * v0] * b0 + sec.surf_langer[3 * v1] * b1 + sec.surf_langer[3 * v2] * b2
    const ly = sec.surf_langer[3 * v0 + 1] * b0 + sec.surf_langer[3 * v1 + 1] * b1 + sec.surf_langer[3 * v2 + 1] * b2
    const lz = sec.surf_langer[3 * v0 + 2] * b0 + sec.surf_langer[3 * v1 + 2] * b1 + sec.surf_langer[3 * v2 + 2] * b2
    const ln = Math.hypot(lx, ly, lz) || 1
    v9LangerArr[3 * hv] = lx / ln; v9LangerArr[3 * hv + 1] = ly / ln; v9LangerArr[3 * hv + 2] = lz / ln
  }

  const strainAttr = new T.BufferAttribute(v9StrainArr, 3)
  headMesh.geometry.setAttribute('v9Strain', strainAttr)
  headMesh.geometry.setAttribute('v9Vascular', new T.BufferAttribute(v9VascArr, 1))
  headMesh.geometry.setAttribute('v9LangerDir', new T.BufferAttribute(v9LangerArr, 3))

  // Pre-unpack linear world-mm -> Head/Brows local displacement 3x3 matrix (only linear part for delta!)
  const headLFromW = toColMajor4(meta.head_local_from_world)
  const headWFromL = toColMajor4(meta.head_world_from_local)
  const browsLFromW = toColMajor4(meta.brows_local_from_world)
  const teethLFromW = toColMajor4(meta.teeth_local_from_world)
  const teethWFromL = toColMajor4(meta.teeth_world_from_local)
  const tongueLFromW = meta.tongue_local_from_world ? toColMajor4(meta.tongue_local_from_world) : teethLFromW
  const tongueWFromL = meta.tongue_world_from_local ? toColMajor4(meta.tongue_world_from_local) : teethWFromL

  // Dequantize SVD bases into Float32 once at load (< 3 ms, makes per-frame 60 Hz decode ultra-fast!)
  const basisDisp = new Float32Array(sec.basis_disp_i16.length)
  const bdScale = meta.basis_disp_scale
  for (let i = 0; i < basisDisp.length; i++) basisDisp[i] = sec.basis_disp_i16[i] * bdScale
  const basisStrain = new Float32Array(sec.basis_strain_i16.length)
  const bsScale = meta.basis_strain_scale
  for (let i = 0; i < basisStrain.length; i++) basisStrain[i] = sec.basis_strain_i16[i] * bsScale

  // Scratch buffers for zero-GC 60 Hz neural inference
  const xNorm = new Float32Array(IN)
  const hCur = new Float32Array(W)
  const hTmp = new Float32Array(W)
  const hTmp2 = new Float32Array(W)
  const cDisp = new Float32Array(Rd)
  const cStrain = new Float32Array(Rs)
  const cDisp0 = new Float32Array(Rd)
  const cStrain0 = new Float32Array(Rs)
  const surfDispLocal = new Float32Array(nSurf * 3)
  const surfDispBrow = new Float32Array(nSurf * 3)
  const surfStrain = new Float32Array(nSurf * 3)
  const tmjMat = new Float32Array(16)
  const tmpMat1 = new Float32Array(16)
  const tmpMat2 = new Float32Array(16)

  function linear(x, w, b, out, inDim, outDim) {
    for (let o = 0; o < outDim; o++) {
      let s = b[o]
      const off = o * inDim
      for (let i = 0; i < inDim; i++) s += w[off + i] * x[i]
      out[o] = s
    }
  }

  function layerNorm(x, gamma, beta, dim) {
    let mean = 0
    for (let i = 0; i < dim; i++) mean += x[i]
    mean /= dim
    let v = 0
    for (let i = 0; i < dim; i++) { const d = x[i] - mean; v += d * d }
    const invStd = 1 / Math.sqrt(v / dim + 1e-5)
    for (let i = 0; i < dim; i++) x[i] = (x[i] - mean) * invStd * gamma[i] + beta[i]
  }

  function forwardRaw(vec, outD, outS) {
    for (let i = 0; i < IN; i++) xNorm[i] = vec[i] / sec.in_scale[i]
    linear(xNorm, sec.in_proj_w, sec.in_proj_b, hCur, IN, W)
    for (let i = 0; i < W; i++) hCur[i] = silu(hCur[i])
    for (let b = 0; b < D; b++) {
      const p = `b${b}_`
      linear(hCur, sec[p + 'fc1_weight'], sec[p + 'fc1_bias'], hTmp, W, W)
      layerNorm(hTmp, sec[p + 'norm1_weight'], sec[p + 'norm1_bias'], W)
      for (let i = 0; i < W; i++) hTmp[i] = silu(hTmp[i])
      // Second linear writes into pre-allocated hTmp2 (zero per-frame GC)
      linear(hTmp, sec[p + 'fc2_weight'], sec[p + 'fc2_bias'], hTmp2, W, W)
      layerNorm(hTmp2, sec[p + 'norm2_weight'], sec[p + 'norm2_bias'], W)
      for (let i = 0; i < W; i++) hCur[i] = silu(hCur[i] + hTmp2[i])
    }
    linear(hCur, sec.head_disp_w, sec.head_disp_b, outD, W, Rd)
    linear(hCur, sec.head_strain_w, sec.head_strain_b, outS, W, Rs)
  }

  // Precompute exact rest anchor f(0) once
  forwardRaw(new Float32Array(IN), cDisp0, cStrain0)

  const engine = createAffectiveEngineV9(meta.muscle_names, meta.muscle_tau_act, meta.muscle_tau_rel)
  const lowerOralIdx = sec.lower_oral_idx
  const lowerTeethIdx = sec.lower_teeth_idx
  const browVid = sec.brow_vid
  const browWeight = sec.brow_weight

  // Precompute Head/Brows displacement 3x3 columns from world-mm to local-mesh units
  const h00 = headLFromW[0], h01 = headLFromW[4], h02 = headLFromW[8]
  const h10 = headLFromW[1], h11 = headLFromW[5], h12 = headLFromW[9]
  const h20 = headLFromW[2], h21 = headLFromW[6], h22 = headLFromW[10]
  const b00 = browsLFromW[0], b01 = browsLFromW[4], b02 = browsLFromW[8]
  const b10 = browsLFromW[1], b11 = browsLFromW[5], b12 = browsLFromW[9]
  const b20 = browsLFromW[2], b21 = browsLFromW[6], b22 = browsLFromW[10]

  const stats = {
    resolution: meta.resolution,
    nTets: meta.n_tets,
    nSurf,
    mlpMs: 0,
    deformMs: 0,
    maxDispMm: 0,
    peakWrinkle: 0,
    vasodilation: 0,
    antagonism: 0,
    tmjDeg: 0,
  }

  function apply(stepOut) {
    const t0 = performance.now()
    forwardRaw(stepOut.stateVec, cDisp, cStrain)
    for (let r = 0; r < Rd; r++) cDisp[r] -= cDisp0[r]
    for (let r = 0; r < Rs; r++) cStrain[r] -= cStrain0[r]

    // Decode outer dermal displacements (mm) -> transform directly into Head & Brows local units
    const stride = nSurf * 3
    surfDispLocal.fill(0); surfStrain.fill(0)
    for (let r = 0; r < Rd; r++) {
      const c = cDisp[r]; if (Math.abs(c) < 1e-7) continue
      const off = r * stride
      for (let j = 0; j < stride; j++) surfDispLocal[j] += c * basisDisp[off + j]
    }
    for (let r = 0; r < Rs; r++) {
      const c = cStrain[r]; if (Math.abs(c) < 1e-7) continue
      const off = r * stride
      for (let j = 0; j < stride; j++) surfStrain[j] += c * basisStrain[off + j]
    }

    let maxD = 0, maxWrinkle = 0
    for (let v = 0; v < nSurf; v++) {
      const k = 3 * v
      const dx = surfDispLocal[k], dy = surfDispLocal[k + 1], dz = surfDispLocal[k + 2]
      const dm = Math.hypot(dx, dy, dz)
      if (dm > maxD) maxD = dm
      if (-surfStrain[k + 1] > maxWrinkle) maxWrinkle = -surfStrain[k + 1]
      surfDispLocal[k]     = h00 * dx + h01 * dy + h02 * dz
      surfDispLocal[k + 1] = h10 * dx + h11 * dy + h12 * dz
      surfDispLocal[k + 2] = h20 * dx + h21 * dy + h22 * dz
      surfDispBrow[k]      = b00 * dx + b01 * dy + b02 * dz
      surfDispBrow[k + 1]  = b10 * dx + b11 * dy + b12 * dz
      surfDispBrow[k + 2]  = b20 * dx + b21 * dy + b22 * dz
    }
    const t1 = performance.now()

    // 1. Transfer displacement + Langer 2D strain onto 91K v8 Head vertices
    const hp = headPos.array
    for (let i = 0; i < nBind; i++) {
      const hv = bindIdx[i], hk = 3 * hv
      const v0 = 3 * bindVid[3 * i], v1 = 3 * bindVid[3 * i + 1], v2 = 3 * bindVid[3 * i + 2]
      const b0 = bindBary[3 * i] * inv65535, b1 = bindBary[3 * i + 1] * inv65535, b2 = bindBary[3 * i + 2] * inv65535
      const bl = bindBlend[i] * inv65535
      hp[hk]     = headRest[hk]     + (surfDispLocal[v0]     * b0 + surfDispLocal[v1]     * b1 + surfDispLocal[v2]     * b2) * bl
      hp[hk + 1] = headRest[hk + 1] + (surfDispLocal[v0 + 1] * b0 + surfDispLocal[v1 + 1] * b1 + surfDispLocal[v2 + 1] * b2) * bl
      hp[hk + 2] = headRest[hk + 2] + (surfDispLocal[v0 + 2] * b0 + surfDispLocal[v1 + 2] * b1 + surfDispLocal[v2 + 2] * b2) * bl
      v9StrainArr[hk]     = (surfStrain[v0]     * b0 + surfStrain[v1]     * b1 + surfStrain[v2]     * b2) * bl
      v9StrainArr[hk + 1] = (surfStrain[v0 + 1] * b0 + surfStrain[v1 + 1] * b1 + surfStrain[v2 + 1] * b2) * bl
      v9StrainArr[hk + 2] = (surfStrain[v0 + 2] * b0 + surfStrain[v1 + 2] * b1 + surfStrain[v2 + 2] * b2) * bl
    }

    // 2. Deep lower oral cavity mucosa + connected-component Lower Teeth follow exact biphasic TMJ rigid matrix!
    tmjRigidMatrix4(stepOut.tmj[0], stepOut.tmj[1], stepOut.tmj[2], meta.tmj_hinge_mm, tmjMat)
    if (lowerOralIdx.length > 0) {
      matMul4(tmjMat, headWFromL, tmpMat1)
      matMul4(headLFromW, tmpMat1, tmpMat2)
      const m = tmpMat2
      for (let i = 0; i < lowerOralIdx.length; i++) {
        const hk = 3 * lowerOralIdx[i]
        const x = headRest[hk], y = headRest[hk + 1], z = headRest[hk + 2]
        hp[hk]     = m[0] * x + m[4] * y + m[8]  * z + m[12]
        hp[hk + 1] = m[1] * x + m[5] * y + m[9]  * z + m[13]
        hp[hk + 2] = m[2] * x + m[6] * y + m[10] * z + m[14]
      }
    }
    headPos.needsUpdate = true
    strainAttr.needsUpdate = true

    if (teethPos && teethRest && lowerTeethIdx.length > 0) {
      matMul4(tmjMat, teethWFromL, tmpMat1)
      matMul4(teethLFromW, tmpMat1, tmpMat2)
      const m = tmpMat2, tp = teethPos.array, tn = teethNrm?.array
      for (let i = 0; i < lowerTeethIdx.length; i++) {
        const tk = 3 * lowerTeethIdx[i]
        const x = teethRest[tk], y = teethRest[tk + 1], z = teethRest[tk + 2]
        tp[tk]     = m[0] * x + m[4] * y + m[8]  * z + m[12]
        tp[tk + 1] = m[1] * x + m[5] * y + m[9]  * z + m[13]
        tp[tk + 2] = m[2] * x + m[6] * y + m[10] * z + m[14]
        if (tn && teethNrmRest) {
          const nx = teethNrmRest[tk], ny = teethNrmRest[tk + 1], nz = teethNrmRest[tk + 2]
          const rx = m[0] * nx + m[4] * ny + m[8] * nz
          const ry = m[1] * nx + m[5] * ny + m[9] * nz
          const rz = m[2] * nx + m[6] * ny + m[10] * nz
          const inv = 1 / (Math.hypot(rx, ry, rz) || 1)
          tn[tk] = rx * inv; tn[tk + 1] = ry * inv; tn[tk + 2] = rz * inv
        }
      }
      teethPos.needsUpdate = true
      if (teethNrm) teethNrm.needsUpdate = true
    }

    // 2b. Tongue rides smoothly on the floor of the mandible (84% TMJ coupling -> never floats at palate!)
    if (tonguePos && tongueRest) {
      tmjRigidMatrix4(stepOut.tmj[0] * 0.84, stepOut.tmj[1] * 0.70, stepOut.tmj[2] * 0.70, meta.tmj_hinge_mm, tmjMat)
      matMul4(tmjMat, tongueWFromL, tmpMat1)
      matMul4(tongueLFromW, tmpMat1, tmpMat2)
      const m = tmpMat2, tp = tonguePos.array, tn = tongueNrm?.array
      const nT = tonguePos.count
      for (let i = 0; i < nT; i++) {
        const tk = 3 * i
        const x = tongueRest[tk], y = tongueRest[tk + 1], z = tongueRest[tk + 2]
        tp[tk]     = m[0] * x + m[4] * y + m[8]  * z + m[12]
        tp[tk + 1] = m[1] * x + m[5] * y + m[9]  * z + m[13]
        tp[tk + 2] = m[2] * x + m[6] * y + m[10] * z + m[14]
        if (tn && tongueNrmRest) {
          const nx = tongueNrmRest[tk], ny = tongueNrmRest[tk + 1], nz = tongueNrmRest[tk + 2]
          const rx = m[0] * nx + m[4] * ny + m[8] * nz
          const ry = m[1] * nx + m[5] * ny + m[9] * nz
          const rz = m[2] * nx + m[6] * ny + m[10] * nz
          const inv = 1 / (Math.hypot(rx, ry, rz) || 1)
          tn[tk] = rx * inv; tn[tk + 1] = ry * inv; tn[tk + 2] = rz * inv
        }
      }
      tonguePos.needsUpdate = true
      if (tongueNrm) tongueNrm.needsUpdate = true
    }

    // 3. Brows follow outer dermal brow displacements
    if (browPos && browRest) {
      const bp = browPos.array
      for (let i = 0; i < browVid.length; i++) {
        const bk = 3 * i, vk = 3 * browVid[i], w = browWeight[i]
        bp[bk]     = browRest[bk]     + surfDispBrow[vk]     * w
        bp[bk + 1] = browRest[bk + 1] + surfDispBrow[vk + 1] * w
        bp[bk + 2] = browRest[bk + 2] + surfDispBrow[vk + 2] * w
      }
      browPos.needsUpdate = true
    }

    const t2 = performance.now()
    stats.mlpMs = +(t1 - t0).toFixed(3)
    stats.deformMs = +(t2 - t1).toFixed(3)
    stats.maxDispMm = +maxD.toFixed(2)
    stats.peakWrinkle = +maxWrinkle.toFixed(3)
    stats.vasodilation = +stepOut.autonomic.vasodilation.toFixed(3)
    stats.antagonism = +stepOut.antagonism.toFixed(3)
    stats.tmjDeg = +(stepOut.tmj[0] * 180 / Math.PI).toFixed(1)

    return {
      halfWidthMm: 22.0 + 4.5 * (stepOut.muscles[engine.idx.zygomaticus_major_L] || 0) - 5.5 * (stepOut.muscles[engine.idx.orbicularis_oris_upper_L] || 0),
      halfHeightMm: Math.max(0.25, stepOut.tmj[0] * 55.0),
    }
  }

  function reset() {
    engine.reset()
    headPos.array.set(headRest); headPos.needsUpdate = true
    v9StrainArr.fill(0); strainAttr.needsUpdate = true
    if (browPos && browRest) { browPos.array.set(browRest); browPos.needsUpdate = true }
    if (teethPos && teethRest) { teethPos.array.set(teethRest); teethPos.needsUpdate = true }
    if (teethNrm && teethNrmRest) { teethNrm.array.set(teethNrmRest); teethNrm.needsUpdate = true }
    if (tonguePos && tongueRest) { tonguePos.array.set(tongueRest); tonguePos.needsUpdate = true }
    if (tongueNrm && tongueNrmRest) { tongueNrm.array.set(tongueNrmRest); tongueNrm.needsUpdate = true }
  }

  return {
    meta,
    engine,
    headIndices: bindIdx,
    apply,
    reset,
    getStats: () => ({ ...stats }),
  }
}
