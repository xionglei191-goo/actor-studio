/**
 * Phase 1 & 3 Browser Runtime: Affective Psychophysiology, 43-Muscle Dual-Pathway Engine
 * & Biphasic TMJ Kinematics (60 Hz pure JS port of runtime/affect_engine.py + physics/muscle_atlas.py).
 */

export const AFFECT_PRESETS = {
  live: {
    label: '自然对话 (V9 语义导演实时驱动)',
    appraisal: { novelty: 0.0, goal_congruence: 0.04, coping_control: 0.45, social_restraint: 0.05, intimacy: 0.45, subtext_conflict: 0.0 },
  },
  joy: {
    label: '喜悦 · Joy (杜兴微笑 + 脸颊潮红)',
    appraisal: { novelty: 0.20, goal_congruence: 0.92, coping_control: 0.70, social_restraint: 0.05, intimacy: 0.88, subtext_conflict: 0.04, plutchik: { joy: 0.90 } },
  },
  trust: {
    label: '信任 · Trust (柔和亲和)',
    appraisal: { novelty: 0.05, goal_congruence: 0.52, coping_control: 0.65, social_restraint: 0.12, intimacy: 0.85, subtext_conflict: 0.0, plutchik: { trust: 0.90 } },
  },
  fear: {
    label: '恐惧 · Fear (惊恐眉 + 颈阔肌 + 苍白)',
    appraisal: { novelty: 0.78, goal_congruence: -0.78, coping_control: -0.75, social_restraint: 0.25, intimacy: 0.15, subtext_conflict: 0.10, plutchik: { fear: 0.90 } },
  },
  surprise: {
    label: '惊讶 · Surprise (全额抬眉 + 瞳孔放大)',
    appraisal: { novelty: 0.95, goal_congruence: 0.10, coping_control: 0.10, social_restraint: 0.05, intimacy: 0.45, subtext_conflict: 0.0, plutchik: { surprise: 0.92 } },
  },
  sadness: {
    label: '悲伤 · Sadness (AU1+4 八字眉 + 降口角 + 泪膜)',
    appraisal: { novelty: -0.10, goal_congruence: -0.88, coping_control: -0.65, social_restraint: 0.35, intimacy: 0.55, subtext_conflict: 0.18, plutchik: { sadness: 0.90 } },
  },
  disgust: {
    label: '厌恶 · Disgust (AU9/10 皱鼻提上唇)',
    appraisal: { novelty: 0.20, goal_congruence: -0.72, coping_control: 0.45, social_restraint: 0.15, intimacy: 0.10, subtext_conflict: 0.05, plutchik: { disgust: 0.90 } },
  },
  anger: {
    label: '愤怒 · Anger (皱眉 + 咬肌紧咬 + 充血)',
    appraisal: { novelty: 0.25, goal_congruence: -0.86, coping_control: 0.85, social_restraint: 0.10, intimacy: 0.12, subtext_conflict: 0.05, plutchik: { anger: 0.90 } },
  },
  anticipation: {
    label: '期待/警觉 · Anticipation (聚焦微眯)',
    appraisal: { novelty: 0.42, goal_congruence: 0.22, coping_control: 0.68, social_restraint: 0.25, intimacy: 0.45, subtext_conflict: 0.05, plutchik: { anticipation: 0.90 } },
  },
  contempt: {
    label: '复合单侧蔑视 · Contempt (左侧嘴角不对称上挑)',
    appraisal: { novelty: 0.12, goal_congruence: -0.58, coping_control: 0.78, social_restraint: 0.35, intimacy: 0.08, subtext_conflict: 0.20, plutchik: { disgust: 0.85, anger: 0.85 } },
  },
  forced_smile: {
    label: '潜台词强颜欢笑 · Forced Smile (自主笑 vs 边缘拮抗)',
    appraisal: { novelty: 0.05, goal_congruence: -0.80, coping_control: -0.45, social_restraint: 0.90, intimacy: 0.72, subtext_conflict: 0.78 },
  },
  sorrow: {
    label: '压抑委屈 (内眉 + 皱眉 + 降口角 + 泪膜)',
    appraisal: { novelty: -0.10, goal_congruence: -0.88, coping_control: -0.65, social_restraint: 0.40, intimacy: 0.55, subtext_conflict: 0.22, plutchik: { sadness: 0.85 } },
  },
  shock: {
    label: '突然惊愕 (交感苍白 + 瞳孔放大 + 张口)',
    appraisal: { novelty: 0.95, goal_congruence: -0.58, coping_control: -0.50, social_restraint: 0.05, intimacy: 0.20, subtext_conflict: 0.05, plutchik: { surprise: 0.88, fear: 0.72 } },
  },
}

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v)
const smoothstep = (lo, hi, x) => {
  const t = clamp((x - lo) / Math.max(hi - lo, 1e-8), 0, 1)
  return t * t * (3 - 2 * t)
}

/**
 * Exact Biphasic TMJ Rigid Transform (hinge around inter-condylar axis + smooth anterior-inferior glide > 8 deg).
 * Returns column-major 16-float matrix matching Three.js Matrix4.elements in canonical mm coordinates.
 */
export function tmjRigidMatrix4(thetaOpenRad, protrudeMm = 0, lateralMm = 0, hingeMm = [0, -26.5, -36.0], out = new Float32Array(16)) {
  const theta = clamp(thetaOpenRad, -0.05, 0.52)
  const c = Math.cos(theta), s = Math.sin(theta)
  const yaw = clamp(lateralMm / 95, -0.10, 0.10)
  const cy = Math.cos(yaw), sy = Math.sin(yaw)

  // R = R_yaw @ R_open
  const r00 = cy, r01 = sy * s, r02 = sy * c
  const r10 = 0,  r11 = c,      r12 = -s
  const r20 = -sy, r21 = cy * s, r22 = cy * c

  const glide = smoothstep(0.14, 0.45, theta)
  const sx = clamp(lateralMm, -6, 6)
  const syShift = -3.8 * glide
  const szShift = 7.5 * glide + clamp(protrudeMm, -3, 6)

  const px = hingeMm[0], py = hingeMm[1], pz = hingeMm[2]
  const tx = px + sx - (r00 * px + r01 * py + r02 * pz)
  const ty = py + syShift - (r10 * px + r11 * py + r12 * pz)
  const tz = pz + szShift - (r20 * px + r21 * py + r22 * pz)

  // Three.js column-major order
  out[0] = r00; out[1] = r10; out[2] = r20; out[3] = 0
  out[4] = r01; out[5] = r11; out[6] = r21; out[7] = 0
  out[8] = r02; out[9] = r12; out[10] = r22; out[11] = 0
  out[12] = tx; out[13] = ty; out[14] = tz; out[15] = 1
  return out
}

export function createAffectiveEngineV9(muscleNames, tauAct, tauRel) {
  const N = muscleNames.length
  const idx = Object.fromEntries(muscleNames.map((n, i) => [n, i]))

  const activation = new Float32Array(N)
  const prevActivation = new Float32Array(N)
  const muscleVel = new Float32Array(N)
  const tmj = new Float32Array(3)
  const prevTmj = new Float32Array(3)
  const tmjVel = new Float32Array(3)
  const uVol = new Float32Array(N)
  const uLim = new Float32Array(N)
  const uSpeech = new Float32Array(N)
  const kSpeech = new Float32Array(N)
  const tmjSpeech = new Float32Array(3)
  const stateVec = new Float32Array((N + 3) * 2)

  let timeS = 0
  let sympathetic = 0.22
  let parasympathetic = 0.65
  let vasodilation = 0.02
  let tearSecretion = 0.15
  let lastAntagonism = 0

  function setPair(vec, base, val, asym = 0) {
    const il = idx[base + '_L'], ir = idx[base + '_R']
    if (il !== undefined) vec[il] = Math.max(vec[il], clamp(val * (1 + asym), 0, 1))
    if (ir !== undefined) vec[ir] = Math.max(vec[ir], clamp(val * (1 - asym), 0, 1))
  }

  function reset() {
    timeS = 0; sympathetic = 0.22; parasympathetic = 0.65; vasodilation = 0.02; tearSecretion = 0.15; lastAntagonism = 0
    activation.fill(0); prevActivation.fill(0); muscleVel.fill(0)
    tmj.fill(0); prevTmj.fill(0); tmjVel.fill(0)
  }

  function appraisalFromPlan(plan) {
    if (!plan) return AFFECT_PRESETS.live.appraisal
    const val = clamp(plan.valence ?? 0.15, -1, 1)
    const aro = clamp(plan.arousal ?? 0.28, 0.05, 1)
    const res = clamp(plan.restraint ?? 0.15, 0, 1)
    const arch = plan.archetype || 'calm_routine'
    const nov = arch === 'joyful_surprise' ? 0.72 : arch === 'puzzled_inquiry' ? 0.52 : clamp((aro - 0.38) * 0.85, -0.2, 0.8)
    const coping = (arch === 'concealed_hurt' || arch === 'disappointed_accept') ? -0.45 : arch === 'restrained_conflict' ? -0.1 : 0.52
    const intimacy = clamp(0.45 + 0.40 * Math.max(0, val), 0.1, 0.95)
    const subtext_conflict = clamp(res * Math.abs(val), 0, 1)
    return { novelty: nov, goal_congruence: val, coping_control: coping, social_restraint: res, intimacy, subtext_conflict }
  }

  /**
   * Bridge live 51-channel ARKit speech tracks from the Mandarin TTS server into 43-muscle
   * articulatory targets + null-space speech stiffness + biphasic TMJ mandible target!
   */
  function speechFromARKit51(face51, faceNames, seal) {
    uSpeech.fill(0); kSpeech.fill(0); tmjSpeech.fill(0)
    if (!face51 || !faceNames) return false
    const ch = name => {
      const i = faceNames.indexOf(name)
      return i >= 0 ? clamp(face51[i], 0, 1) : 0
    }

    const jawOpen = ch('jawOpen')
    const mouthClose = ch('mouthClose')
    const pucker = ch('mouthPucker')
    const funnel = ch('mouthFunnel')
    const press = 0.5 * (ch('mouthPressLeft') + ch('mouthPressRight'))
    const rollLo = ch('mouthRollLower')
    const smileL = ch('mouthSmileLeft'), smileR = ch('mouthSmileRight')
    const stretch = 0.5 * (ch('mouthStretchLeft') + ch('mouthStretchRight'))
    const lowerDn = 0.5 * (ch('mouthLowerDownLeft') + ch('mouthLowerDownRight'))
    const upperUp = 0.5 * (ch('mouthUpperUpLeft') + ch('mouthUpperUpRight'))
    const frown = 0.5 * (ch('mouthFrownLeft') + ch('mouthFrownRight'))
    const browUp = ch('browInnerUp')
    const browOut = 0.5 * (ch('browOuterUpLeft') + ch('browOuterUpRight'))
    const browDn = 0.5 * (ch('browDownLeft') + ch('browDownRight'))
    const cheekSq = 0.5 * (ch('cheekSquintLeft') + ch('cheekSquintRight'))
    const jawFwd = ch('jawForward')
    const jawLat = ch('jawLeft') - ch('jawRight')

    // Bilabial closure / press
    const bilabial = clamp(Math.max(mouthClose * 0.9, press * 1.1, seal), 0, 1)
    if (bilabial > 0.02) {
      setPair(uSpeech, 'orbicularis_oris_upper', 0.78 * bilabial)
      setPair(uSpeech, 'orbicularis_oris_lower', 0.80 * bilabial)
      setPair(kSpeech, 'orbicularis_oris_upper', 0.90 * bilabial)
      setPair(kSpeech, 'orbicularis_oris_lower', 0.90 * bilabial)
      setPair(uSpeech, 'mentalis', 0.28 * bilabial)
    }

    // Rounding / funnel (/u/, /o/, /ü/, /zh/)
    const round = clamp(Math.max(pucker, funnel * 0.85), 0, 1)
    if (round > 0.02) {
      setPair(uSpeech, 'orbicularis_oris_upper', 0.82 * round)
      setPair(uSpeech, 'orbicularis_oris_lower', 0.82 * round)
      setPair(kSpeech, 'orbicularis_oris_upper', 0.82 * round)
      setPair(kSpeech, 'orbicularis_oris_lower', 0.82 * round)
      setPair(uSpeech, 'buccinator', 0.35 * round)
    }

    // Lip roll / labiodental /f/
    if (rollLo > 0.04) {
      setPair(uSpeech, 'orbicularis_oris_lower', 0.65 * rollLo)
      setPair(uSpeech, 'mentalis', 0.45 * rollLo)
      setPair(kSpeech, 'orbicularis_oris_lower', 0.82 * rollLo)
    }

    // Spread / smile / retraction
    const smile = 0.5 * (smileL + smileR)
    const asym = (smileL - smileR) * 0.5
    if (smile > 0.02) {
      setPair(uSpeech, 'zygomaticus_major', 0.85 * smile, asym)
      setPair(uSpeech, 'zygomaticus_minor', 0.32 * smile, asym)
      setPair(kSpeech, 'zygomaticus_major', 0.45 * smile)
    }
    if (stretch > 0.02) {
      setPair(uSpeech, 'risorius', 0.65 * stretch)
      setPair(uSpeech, 'buccinator', 0.32 * stretch)
      setPair(kSpeech, 'risorius', 0.55 * stretch)
    }
    if (upperUp > 0.02) setPair(uSpeech, 'levator_labii_superioris', 0.65 * upperUp)
    if (lowerDn > 0.02) setPair(uSpeech, 'depressor_labii_inferioris', 0.72 * lowerDn)
    if (frown > 0.02) setPair(uSpeech, 'depressor_anguli_oris', 0.65 * frown)
    if (browUp > 0.02) setPair(uSpeech, 'frontalis_medial', 0.75 * browUp)
    if (browOut > 0.02) setPair(uSpeech, 'frontalis_lateral', 0.72 * browOut)
    if (browDn > 0.02) {
      setPair(uSpeech, 'corrugator_supercilii', 0.75 * browDn)
      if (idx.procerus !== undefined) uSpeech[idx.procerus] = Math.max(uSpeech[idx.procerus], 0.42 * browDn)
    }
    if (cheekSq > 0.02) setPair(uSpeech, 'orbicularis_oculi_orbital', 0.68 * cheekSq)

    // Effective TMJ mandible opening (suppressed cleanly during bilabial mouthClose!)
    const effJaw = clamp(jawOpen * (1 - 0.82 * mouthClose), 0, 1)
    if (idx.digastric_jaw_open !== undefined) {
      uSpeech[idx.digastric_jaw_open] = 0.88 * effJaw
      kSpeech[idx.digastric_jaw_open] = 0.90 * Math.max(effJaw, bilabial)
    }
    if (effJaw > 0.04) {
      setPair(uSpeech, 'depressor_labii_inferioris', 0.28 * effJaw)
    }

    tmjSpeech[0] = 0.36 * effJaw // up to ~20.6 deg smooth Mandarin articulation
    tmjSpeech[1] = 2.0 * jawFwd + 1.2 * round - 0.4 * bilabial
    tmjSpeech[2] = 3.2 * jawLat
    return true
  }

  const oralIndices = new Set(Object.entries(idx).filter(([name]) =>
    /^(orbicularis_oris|buccinator|mentalis|depressor_labii|digastric_jaw)/.test(name)).map(([,i])=>i))

  function step(dtIn, { appraisal, face51 = null, faceNames = null, nativeV9 = null, manualMuscles = null, manualTmj = null, speechRefined = false, bilabialSeal = 0 } = {}) {
    const dt = clamp(dtIn || 1 / 60, 1e-4, 0.05)
    timeS += dt
    prevActivation.set(activation)
    prevTmj.set(tmj)

    const app = appraisal || AFFECT_PRESETS.live.appraisal
    uVol.fill(0); uLim.fill(0)

    const pos = Math.max(0, app.goal_congruence)
    const neg = Math.max(0, -app.goal_congruence)
    const nov = Math.max(0, app.novelty)
    const res = clamp(app.social_restraint, 0, 1)
    const conf = clamp(app.subtext_conflict ?? res * Math.abs(app.goal_congruence), 0, 1)
    const helpless = Math.max(0, -app.coping_control)
    const agency = Math.max(0, app.coping_control)
    const intimacy = clamp(app.intimacy ?? 0.5, 0, 1)
    const pl = app.plutchik || null

    // 1. Voluntary social display vs Involuntary limbic leakage (+ Plutchik 8-Primary & Asymmetric Contempt!)
    if (pos > 0.05) {
      const sg = pos * (1 - 0.45 * res)
      setPair(uVol, 'zygomaticus_major', 0.85 * sg, 0.04)
      setPair(uVol, 'zygomaticus_minor', 0.38 * sg)
      setPair(uVol, 'orbicularis_oculi_orbital', 0.65 * sg * (1 - 0.6 * res))
      setPair(uVol, 'risorius', 0.26 * sg)
    } else if (conf > 0.28) {
      const ms = 0.56 * conf * (0.6 + 0.4 * intimacy)
      setPair(uVol, 'zygomaticus_major', 0.62 * ms, 0.08)
      setPair(uVol, 'risorius', 0.68 * ms, 0.06)
      setPair(uVol, 'orbicularis_oris_upper', 0.26 * res)
      setPair(uVol, 'orbicularis_oris_lower', 0.30 * res)
    } else if (neg > 0.15 && agency > 0.35 && res < 0.45) {
      setPair(uVol, 'corrugator_supercilii', 0.68 * neg * agency)
      if (idx.procerus !== undefined) uVol[idx.procerus] = 0.42 * neg * agency
      setPair(uVol, 'masseter', 0.45 * neg * agency)
      setPair(uVol, 'nasalis', 0.28 * neg * agency)
    }

    const distress = neg * (0.55 + 0.45 * helpless)
    if (distress > 0.08 && !(pl && (pl.disgust > 0.4 || pl.anger > 0.5))) {
      const leak = 0.55 + 0.45 * (1 - 0.35 * res)
      setPair(uLim, 'frontalis_medial', 0.64 * distress * leak)
      setPair(uLim, 'corrugator_supercilii', 0.78 * distress * leak)
      setPair(uLim, 'depressor_anguli_oris', 0.68 * distress * leak)
      setPair(uLim, 'mentalis', 0.55 * distress * (0.4 + 0.6 * res))
      setPair(uLim, 'platysma', 0.22 * distress * res)
    }
    if (nov > 0.18) {
      setPair(uLim, 'frontalis_medial', 0.85 * nov)
      setPair(uLim, 'frontalis_lateral', 0.80 * nov)
      if (idx.digastric_jaw_open !== undefined) {
        uLim[idx.digastric_jaw_open] = Math.max(uLim[idx.digastric_jaw_open], 0.52 * nov * (1 - 0.6 * res))
      }
    }
    if (pl) {
      if (pl.disgust > 0.05) {
        setPair(uLim, 'levator_labii_sup_alaeque_nasi', 0.78 * pl.disgust)
        setPair(uLim, 'levator_labii_superioris', 0.55 * pl.disgust)
        setPair(uLim, 'nasalis', 0.65 * pl.disgust)
        setPair(uLim, 'orbicularis_oculi_palpebral', 0.35 * pl.disgust)
      }
      if (pl.anger > 0.05) {
        setPair(uLim, 'corrugator_supercilii', 0.80 * pl.anger)
        if (idx.procerus !== undefined) uLim[idx.procerus] = Math.max(uLim[idx.procerus], 0.58 * pl.anger)
        setPair(uLim, 'masseter', 0.65 * pl.anger)
      }
      if (pl.fear > 0.05) {
        setPair(uLim, 'frontalis_medial', 0.70 * pl.fear)
        setPair(uLim, 'corrugator_supercilii', 0.55 * pl.fear)
        setPair(uLim, 'risorius', 0.56 * pl.fear)
        setPair(uLim, 'platysma', 0.58 * pl.fear)
      }
      if (pl.anticipation > 0.05) {
        setPair(uVol, 'orbicularis_oculi_palpebral', 0.42 * pl.anticipation)
      }
      // Compound Contempt (anger * disgust) -> unilateral left smirk!
      const contempt = Math.sqrt(Math.max(0, (pl.anger || 0) * (pl.disgust || 0)))
      if (contempt > 0.1) {
        if (idx.buccinator_L !== undefined) uVol[idx.buccinator_L] = Math.max(uVol[idx.buccinator_L], 0.66 * contempt)
        if (idx.zygomaticus_major_L !== undefined) uVol[idx.zygomaticus_major_L] = Math.max(uVol[idx.zygomaticus_major_L], 0.50 * contempt)
        if (idx.levator_anguli_oris_L !== undefined) uVol[idx.levator_anguli_oris_L] = Math.max(uVol[idx.levator_anguli_oris_L], 0.42 * contempt)
      }
    }

    // 2. Autonomic Nervous System ODE
    const tgtSymp = clamp(0.18 + 0.52 * Math.max(nov, neg, 0.65 * pos) + 0.24 * nov * (neg + 0.6 * helpless) + 0.28 * conf, 0.08, 0.96)
    const tgtPara = clamp(0.75 - 0.55 * tgtSymp + 0.20 * pos * (1 - nov), 0.10, 0.92)
    const blush = 0.58 * pos * intimacy + 0.48 * neg * agency + 0.35 * conf * intimacy
    const pallor = 0.65 * nov * (neg + 0.35 * helpless) + 0.35 * neg * helpless * (1 - intimacy)
    const tgtVaso = clamp(blush - pallor, -0.85, 0.92)
    const tgtTear = clamp(0.14 + 0.68 * distress + 0.22 * pos * nov, 0.10, 0.95)

    const tauS = tgtSymp > sympathetic ? 0.35 : 3.80
    sympathetic += (tgtSymp - sympathetic) * (1 - Math.exp(-dt / tauS))
    parasympathetic += (tgtPara - parasympathetic) * (1 - Math.exp(-dt / 1.80))
    vasodilation += (tgtVaso - vasodilation) * (1 - Math.exp(-dt / 2.20))
    tearSecretion += (tgtTear - tearSecretion) * (1 - Math.exp(-dt / 2.80))

    // 3. Native V9-Bio-43M neural stream OR ARKit-51 bridge + optional manual override
    const hasNativeV9 = !!(nativeV9 && nativeV9.length >= N + 3)
    const hasSpeech = (!hasNativeV9 || speechRefined) && speechFromARKit51(face51, faceNames, bilabialSeal)
    const antagonism = hasNativeV9
      ? Math.min(
          (nativeV9[idx.zygomaticus_major_L] || 0) + (nativeV9[idx.risorius_L] || 0),
          (nativeV9[idx.depressor_anguli_oris_L] || 0) + (nativeV9[idx.corrugator_supercilii_L] || 0),
        )
      : Math.min(
          (uVol[idx.zygomaticus_major_L] || 0) + (uVol[idx.risorius_L] || 0),
          (uLim[idx.depressor_anguli_oris_L] || 0) + (uLim[idx.mentalis_L] || 0),
        )
    lastAntagonism = antagonism
    const tremor = antagonism > 0.08 ? 0.022 * antagonism * Math.sin(2 * Math.PI * 9.5 * timeS) : 0

    for (let i = 0; i < N; i++) {
      let cmd = hasNativeV9 ? clamp(nativeV9[i], 0, 1) : clamp(uVol[i] + uLim[i], 0, 1)
      if (hasSpeech && !hasNativeV9) cmd = clamp(uSpeech[i] + (1 - kSpeech[i]) * cmd, 0, 1)
      if (hasSpeech && hasNativeV9 && oralIndices.has(i)) cmd += kSpeech[i] * (uSpeech[i] - cmd)
      if (manualMuscles && manualMuscles[i] > 0) cmd = Math.max(cmd, clamp(manualMuscles[i], 0, 1))
      if (tremor !== 0 && (i === idx.depressor_anguli_oris_L || i === idx.depressor_anguli_oris_R || i === idx.mentalis_L || i === idx.mentalis_R)) {
        cmd = clamp(cmd + tremor, 0, 1)
      }
      const tau = hasNativeV9 ? Math.min(0.032, cmd >= activation[i] ? tauAct[i] : tauRel[i]) : (cmd >= activation[i] ? tauAct[i] : tauRel[i])
      const a = 1 - Math.exp(-dt / Math.max(tau, 1e-3))
      activation[i] = clamp(activation[i] + (cmd - activation[i]) * a, 0, 1)
      muscleVel[i] = (activation[i] - prevActivation[i]) / dt
    }

    // 4. Biphasic TMJ target tracking
    let tgtTheta = 0, tgtProt = 0, tgtLat = 0
    if (manualTmj) {
      tgtTheta = manualTmj[0]; tgtProt = manualTmj[1] || 0; tgtLat = manualTmj[2] || 0
    } else if (hasNativeV9) {
      tgtTheta = hasSpeech ? tmjSpeech[0] : clamp(nativeV9[N], 0, 0.46)
      tgtProt = clamp(nativeV9[N + 1], -3.5, 4.5)
      tgtLat = clamp(nativeV9[N + 2], -3.5, 3.5)
    } else if (hasSpeech) {
      tgtTheta = tmjSpeech[0]; tgtProt = tmjSpeech[1]; tgtLat = tmjSpeech[2]
    } else {
      const dig = activation[idx.digastric_jaw_open] || 0
      const mass = 0.5 * ((activation[idx.masseter_L] || 0) + (activation[idx.masseter_R] || 0))
      tgtTheta = Math.max(0, 0.36 * dig - 0.10 * mass)
    }
    const ta = 1 - Math.exp(-dt / (hasNativeV9 ? 0.030 : 0.052))
    tmj[0] += (tgtTheta - tmj[0]) * ta
    if (!manualTmj && hasSpeech && bilabialSeal > .5) tmj[0] = Math.min(tmj[0], .36 * .15)
    tmj[1] += (tgtProt - tmj[1]) * ta
    tmj[2] += (tgtLat - tmj[2]) * ta
    for (let k = 0; k < 3; k++) tmjVel[k] = (tmj[k] - prevTmj[k]) / dt

    // Pack exact 92-D state vector for NeuralSoftTissueField
    stateVec.set(activation, 0)
    stateVec.set(tmj, N)
    stateVec.set(muscleVel, N + 3)
    stateVec.set(tmjVel, N + 3 + N)

    return {
      stateVec,
      muscles: activation,
      tmj,
      antagonism: lastAntagonism,
      autonomic: {
        sympathetic,
        parasympathetic,
        vasodilation,
        pupilDriveMm: 0.85 * (sympathetic - 0.22),
        tearSecretion,
      },
    }
  }

  return { idx, reset, appraisalFromPlan, step }
}
