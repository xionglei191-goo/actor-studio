// Ocular motion, autonomic pupil biophysics, cognitive gaze, and tear-film physiology.
// Head-local millimetres, +Z forward, +Y up; positive yaw looks toward +X and positive pitch looks up. Time is in seconds.
const RAD = Math.PI / 180;
const HZ = 240;
const H = 1 / HZ;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const finite = (x, fallback) => Number.isFinite(x) ? x : fallback;
const approach = (value, goal, tau) => value + (goal - value) * -Math.expm1(-H / tau);
const ease = t => t*t*t * (10 + t*(-15 + 6*t));
const smooth01 = t => { const u = clamp(t, 0, 1); return u * u * (3 - 2 * u); };
const vector = p => p != null && p.length >= 3 && [p[0],p[1],p[2]].every(Number.isFinite);
const FORWARD = [0,0,1], ORIGIN = [0,0,0];
const COGNITIVE_STATES = new Set(['neutral', 'listening', 'thinking', 'speaking', 'emphasizing', 'yielding']);

export function aimDirection(yaw, pitch) {
  const cp=Math.cos(pitch);
  return [Math.sin(yaw)*cp, Math.sin(pitch), Math.cos(yaw)*cp];
}

// Pass a column-major inverse head matrix (or THREE.Matrix4). World point and
// matrix translations must use the same units. Convert the result to mm if needed.
export function transformTargetToHead(point, inverseHead, millimetresPerUnit=1) {
  const m=inverseHead?.elements || inverseHead;
  if (!vector(point) || !m || m.length !== 16) throw TypeError('Expected a point and a column-major inverse head matrix');
  const [x,y,z]=point;
  const w=m[3]*x+m[7]*y+m[11]*z+m[15];
  if (!Number.isFinite(w) || Math.abs(w)<1e-12) throw RangeError('Head transform produced an invalid point');
  return [m[0]*x+m[4]*y+m[8]*z+m[12],m[1]*x+m[5]*y+m[9]*z+m[13],m[2]*x+m[6]*y+m[10]*z+m[14]]
    .map(v=>v*millimetresPerUnit/w);
}

export function solveEyeAim(target, eyeCenter=ORIGIN, limits={}) {
  if (!vector(target) || !vector(eyeCenter)) return {yaw:0,pitch:0,direction:FORWARD.slice(),reachable:false,distance:0};
  const x=target[0]-eyeCenter[0], y=target[1]-eyeCenter[1], z=target[2]-eyeCenter[2];
  const distance=Math.hypot(x,y,z);
  if (distance<1e-8) return {yaw:0,pitch:0,direction:FORWARD.slice(),reachable:false,distance};
  const rawYaw=Math.atan2(x,z), rawPitch=Math.atan2(y,Math.hypot(x,z));
  const yaw=clamp(rawYaw,-(limits.maxYaw??48*RAD),limits.maxYaw??48*RAD);
  const pitch=clamp(rawPitch,limits.minPitch??-42*RAD,limits.maxPitch??34*RAD);
  return {yaw,pitch,direction:aimDirection(yaw,pitch),distance,reachable:yaw===rawYaw&&pitch===rawPitch};
}

export function solveBinocularTarget(target,leftCenter,rightCenter,limits={}) {
  const left=solveEyeAim(target,leftCenter,limits),right=solveEyeAim(target,rightCenter,limits);
  const alignment=left.direction.reduce((sum,x,i)=>sum+x*right.direction[i],0);
  return {left,right,vergence:Math.acos(clamp(alignment,-1,1)),reachable:left.reachable&&right.reachable};
}

// Watson and Yellott, J Vis 2012, DOI 10.1167/12.10.12. Binocular adapting field.
// Their formula predicts the entrance pupil. Return the physical iris aperture.
export function lightAdaptedPupil(luminance,age=32,fieldAreaDeg2=1800,entranceMagnification=1.118) {
  const flux=clamp(finite(luminance,35),.0001,1e6)*clamp(finite(fieldAreaDeg2,1800),1,20000);
  const scaled=Math.pow(flux/846,.41);
  const reference=7.75-5.75*scaled/(scaled+2);
  const apparent=reference+(clamp(finite(age,32),18,83)-28.58)*(.02132-.009562*reference);
  return apparent/clamp(finite(entranceMagnification,1.118),1,1.35);
}

// Near-triad accommodation/vergence miosis: subtle constriction up to -0.35 mm inside 450 mm.
export function nearVergenceMiosis(distanceMm) {
  if (!Number.isFinite(distanceMm) || distanceMm <= 1e-6 || distanceMm >= 450) return 0;
  return -0.35 * smooth01((450 - distanceMm) / (450 - 130));
}

function seeded(seed, stream) {
  let s=(seed ^ Math.imul(stream+1,0x9e3779b9)) >>> 0;
  return () => {
    s=(s+0x6d2b79f5)>>>0;
    let x=Math.imul(s^(s>>>15),s|1);
    x ^= x+Math.imul(x^(x>>>7),x|61);
    return ((x^(x>>>14))>>>0)/4294967296;
  };
}

function sym(rng) { return (rng()+rng()+rng()-1.5)*2; }
function secondsUntilBlink(rng) {
  // Gamma-distributed waiting time with a refractory interval.
  return 1.05-.98*Math.log(Math.max(1e-10,(1-rng())*(1-rng())*(1-rng())));
}

export function createPhysiology(options={}) {
  const seed=Number.isFinite(options.seed)?options.seed>>>0:7361;
  const defaultAge=finite(options.age,32), initialLight=Math.max(.0001,finite(options.initialLuminance,35));
  const initialArousal=clamp(finite(options.initialArousal,0),0,1);
  const minPupil=finite(options.minPupilDiameter,1.8),maxPupil=finite(options.maxPupilDiameter,7.4);
  if (!(minPupil>0&&maxPupil>minPupil)) throw RangeError('Invalid physical pupil diameter bounds');
  const fieldArea=finite(options.fieldAreaDeg2,1800),mag=finite(options.entranceMagnification,1.118);
  const fixationEnabled=options.fixation!==false, blinksEnabled=options.spontaneousBlinks!==false;
  const hippusGain=Math.max(0,finite(options.hippusAmplitude,.035));
  const delayTicks=Math.max(1,Math.round(clamp(finite(options.pupilLatency,.20),.04,.8)*HZ));
  const arousalDelayTicks=Math.max(1,Math.round(clamp(finite(options.arousalLatency,.32),.05,1.2)*HZ));
  const tauConstriction=clamp(finite(options.pupilConstrictionTau,.22),.05,1.5);
  const tauDilation=clamp(finite(options.pupilDilationTau,.88),.15,3.0);
  const tauArousal=clamp(finite(options.arousalTau,.65),.10,3.0);
  const arousalGainMm=clamp(finite(options.arousalDilationMm,.65),0,1.5);
  const tearDecayTau=clamp(finite(options.tearFilmTau,6.5),1.5,25.0);
  const lightHistory=new Float64Array(delayTicks);
  const arousalHistory=new Float64Array(arousalDelayTicks);
  const defaultEyeCenter=vector(options.eyeCenter)?[options.eyeCenter[0],options.eyeCenter[1],options.eyeCenter[2]]:ORIGIN.slice();

  let macroRandom,fixRandom,blinkRandom,linkedRandom,pupilRandom,cogRandom;
  let t,ticks,accumulator,paused,age,light,delayedLight,lightIndex,pupilBase,pupil,pupilGoal,pupilCompositeGoal;
  let arousal,delayedArousal,arousalIndex,arousalDilation,vergenceMiosis,vergenceMiosisGoal;
  let pupilManual,priorPupilManual,pupilRelease,ph1,ph2,pupilMode;
  let eyeCenter,target,aim,baseYaw,basePitch,yaw,pitch,speed,mode,flight,fireAt,maySaccade,saccades;
  let cognitiveMode,restraint,aversionActive,aversionYaw,aversionPitch,aversionUntil,nextAversionCheck;
  let driftX,driftY,driftVX,driftVY,microX,microY,micro,mayMicro,micros;
  let naturalBlink,nextBlink,lastBlink,linkedAt,blink,blinkPhase,blinkKind,blinkCount;
  let blinkManual,priorBlinkManual,blinkRelease,sharedDirection;
  let tearFilm,meniscusWetness,blinkWiped;
  const macroThreshold=1.25*RAD;

  function reset() {
    macroRandom=seeded(seed,0); fixRandom=seeded(seed,1); blinkRandom=seeded(seed,2);
    linkedRandom=seeded(seed,3); pupilRandom=seeded(seed,4); cogRandom=seeded(seed,5);
    t=ticks=accumulator=0; paused=false; age=defaultAge; light=delayedLight=initialLight;
    lightHistory.fill(initialLight); lightIndex=0;
    arousal=delayedArousal=initialArousal; arousalHistory.fill(initialArousal); arousalIndex=0;
    arousalDilation=arousalGainMm*initialArousal; vergenceMiosis=vergenceMiosisGoal=0;
    ph1=pupilRandom()*2*Math.PI;ph2=pupilRandom()*2*Math.PI;
    pupilBase=clamp(lightAdaptedPupil(light,age,fieldArea,mag),minPupil,maxPupil);
    pupilGoal=pupilBase; pupilCompositeGoal=clamp(pupilBase+arousalDilation,minPupil,maxPupil);
    pupil=clamp(pupilCompositeGoal+hippusGain*(.67*Math.sin(ph1)+.33*Math.sin(ph2)),minPupil,maxPupil);
    pupilManual=null; priorPupilManual=false; pupilRelease=0; pupilMode='steady';
    eyeCenter=defaultEyeCenter.slice(); target=null; aim=solveEyeAim(null,eyeCenter,options); sharedDirection=null;
    cognitiveMode='neutral'; restraint=0; aversionActive=false; aversionYaw=aversionPitch=0; aversionUntil=0; nextAversionCheck=0;
    baseYaw=yaw=finite(options.initialYaw,0); basePitch=pitch=finite(options.initialPitch,0); speed=0;
    mode='fixation'; flight=null; fireAt=Infinity; maySaccade=0; saccades=0;
    driftX=driftY=driftVX=driftVY=microX=microY=0; micro=null; micros=0; mayMicro=.42+fixRandom();
    naturalBlink=null; nextBlink=secondsUntilBlink(blinkRandom); lastBlink=-4; linkedAt=Infinity;
    blink=blinkCount=blinkRelease=0; blinkPhase='open'; blinkKind='none'; blinkManual=null; priorBlinkManual=false;
    tearFilm=.82; blinkWiped=false; meniscusWetness=clamp(.32+.48*tearFilm+.35*arousal,0,1);
    return getState();
  }

  function signalTarget(point) {
    if (point==null) {
      target=null;sharedDirection=null;fireAt=Infinity;linkedAt=Infinity;
      return;
    }
    if (!vector(point)) throw TypeError('Gaze target must be a finite head-local XYZ point or null');
    target=[point[0],point[1],point[2]];
    // Shared head-centred direction keeps large-shift blink decisions consensual.
    const shared=solveEyeAim(target,options.cyclopeanCenter||ORIGIN).direction;
    if (sharedDirection) {
      const cos=shared.reduce((s,v,i)=>s+v*sharedDirection[i],0);
      const angle=Math.acos(clamp(cos,-1,1))/RAD;
      if (blinksEnabled&&angle>16&&t-lastBlink>1.15&&linkedAt===Infinity) {
        const chance=clamp((angle-14)/48,.03,.82);
        if (linkedRandom()<chance) linkedAt=t+.095+linkedRandom()*.043;
      }
    }
    sharedDirection=shared;
  }

  function advanceCognitiveGaze() {
    // Emphasizing or yielding immediately re-engages mutual gaze via main-sequence saccade.
    if (!target || cognitiveMode==='emphasizing' || cognitiveMode==='yielding' || cognitiveMode==='listening' || (cognitiveMode==='neutral' && restraint<.42)) {
      if (aversionActive) {
        aversionActive=false; aversionYaw=0; aversionPitch=0; fireAt=Infinity;
      }
      return;
    }
    const wantsAversion = cognitiveMode==='thinking' || restraint>=.42 || (cognitiveMode==='speaking' && restraint>=.32);
    if (!wantsAversion) {
      if (aversionActive) { aversionActive=false; aversionYaw=0; aversionPitch=0; fireAt=Infinity; }
      return;
    }
    if (aversionActive) {
      if (t>=aversionUntil) {
        aversionActive=false; aversionYaw=0; aversionPitch=0; fireAt=Infinity;
        nextAversionCheck=t+.45+.65*cogRandom();
      }
      return;
    }
    if (t<nextAversionCheck) return;
    const drive=clamp((cognitiveMode==='thinking'?.72:.28)+.55*restraint,0,1);
    const ampDeg=8+8*clamp(.35*drive+.65*cogRandom(),0,1); // Strictly 8°–16°
    const sideSign=cogRandom()<.5?-1:1;
    // High restraint biases downward-lateral reflection; pure lexical/memory thinking biases lateral or upward-lateral.
    const elevRatio=restraint>=.48 ? -(.30+.28*cogRandom()) : (cogRandom()<.62 ? (.18+.28*cogRandom()) : -(.15+.22*cogRandom()));
    const pitchPart=ampDeg*elevRatio*RAD;
    const yawPart=sideSign*Math.sqrt(Math.max(0,(ampDeg*RAD)**2-pitchPart*pitchPart));
    aversionYaw=yawPart;
    aversionPitch=pitchPart;
    aversionActive=true;
    aversionUntil=t+(.62+.95*cogRandom())*(cognitiveMode==='thinking'?1.1:.75);
    fireAt=Infinity;
  }

  function moveEye() {
    advanceCognitiveGaze();
    const maxYaw=options.maxYaw??48*RAD, minPitch=options.minPitch??-42*RAD, maxPitch=options.maxPitch??34*RAD;
    const effYaw=clamp(aim.yaw+aversionYaw,-maxYaw,maxYaw);
    const effPitch=clamp(aim.pitch+aversionPitch,minPitch,maxPitch);
    if (flight) {
      // If cognitive turn-taking cancels aversion mid-hesitation, allow immediate snap-back after flight or retarget if large.
      const u=clamp((t-flight.start)/flight.duration,0,1),k=ease(u);
      baseYaw=flight.x0+(flight.x1-flight.x0)*k;
      basePitch=flight.y0+(flight.y1-flight.y0)*k;
      mode='saccade';
      if (u>=1) { flight=null;maySaccade=t+.065;mode='fixation'; }
      return;
    }
    if (!target) {
      mode='return';baseYaw=approach(baseYaw,0,.19);basePitch=approach(basePitch,0,.19);
      if (Math.hypot(baseYaw,basePitch)<.03*RAD) mode='fixation';
      return;
    }
    const dx=effYaw-baseYaw,dy=effPitch-basePitch;
    const arc=Math.hypot(dx*Math.cos((effPitch+basePitch)*.5),dy);
    if (arc>macroThreshold) {
      if (fireAt===Infinity) {
        const snapBack=(cognitiveMode==='emphasizing'||cognitiveMode==='yielding');
        const lat=snapBack?(.045+.025*macroRandom()):(.105+.055*macroRandom());
        fireAt=Math.max(t+lat,snapBack?t:maySaccade);
      }
      mode='latency';
      if (t+1e-10>=fireAt) {
        // Approximate human saccadic main sequence using a minimum-jerk time profile.
        // Bahill, Clark and Stark, DOI 10.1016/0025-5564(75)90075-9.
        flight={start:t,duration:.028+.0024*(arc/RAD),x0:baseYaw,y0:basePitch,x1:effYaw,y1:effPitch};
        fireAt=Infinity;mode='saccade';saccades++;
      }
    } else {
      fireAt=Infinity;
      baseYaw=approach(baseYaw,effYaw,.046);basePitch=approach(basePitch,effPitch,.046);
      mode=arc>.2*RAD?'pursuit':'fixation';
    }
  }

  function fixation() {
    if (!fixationEnabled) return;
    // Band-limited velocity produces a continuous drift. Independent compartments
    // of the seeded generator keep pupil/blink behaviour independent of this noise.
    const decay=Math.exp(-H/.105), jitter=.17*RAD*Math.sqrt(1-decay*decay);
    driftVX=driftVX*decay+jitter*sym(fixRandom);driftVY=driftVY*decay+jitter*sym(fixRandom);
    driftX=clamp(driftX+H*(driftVX-driftX/.66),-.095*RAD,.095*RAD);
    driftY=clamp(driftY+H*(driftVY-driftY/.66),-.095*RAD,.095*RAD);
    if (t>=mayMicro) {
      mayMicro=t+.38-Math.log(Math.max(1e-8,1-fixRandom()))*.64;
      const angle=fixRandom()*Math.PI*2,amplitude=(.035+.105*fixRandom())*RAD;
      if (mode==='fixation' && blink<.20) {
        micro={start:t,duration:.013+.011*(amplitude/RAD)/.14,x0:microX,y0:microY,
          x1:amplitude*Math.cos(angle)-.4*driftX,y1:amplitude*Math.sin(angle)-.4*driftY};
        micros++;
      }
    }
    if (micro) {
      const u=clamp((t-micro.start)/micro.duration,0,1),k=ease(u);
      microX=micro.x0+(micro.x1-micro.x0)*k; microY=micro.y0+(micro.y1-micro.y0)*k;
      if (u>=1) micro=null;
    } else {
      microX=approach(microX,0,.85);microY=approach(microY,0,.85);
    }
  }

  function startBlink(kind) {
    if (naturalBlink || t-lastBlink<1.05 || blinkManual!==null) return;
    const partial=blinkRandom()<.21;
    naturalBlink={start:t,peak:partial?.50+.37*blinkRandom():1,close:.053+.031*blinkRandom(),
      hold:partial?.006:.012+.021*blinkRandom(),open:.103+.072*blinkRandom(),kind};
    lastBlink=t; blinkCount++;
  }

  function advanceLid() {
    if (blinksEnabled&&t>=linkedAt) { linkedAt=Infinity;startBlink('gaze-shift'); }
    if (blinksEnabled&&t>=nextBlink) { nextBlink=t+secondsUntilBlink(blinkRandom);startBlink('spontaneous'); }
    let auto=0;blinkPhase='open';blinkKind='none';
    if (naturalBlink) {
      const b=naturalBlink,d=t-b.start;blinkKind=b.kind;
      if (d<b.close) { blinkPhase='closing';auto=b.peak*ease(d/b.close); }
      else if (d<b.close+b.hold) { blinkPhase='closed';auto=b.peak; }
      else if (d<b.close+b.hold+b.open) { blinkPhase='opening';auto=b.peak*(1-ease((d-b.close-b.hold)/b.open)); }
      else { naturalBlink=null;blinkKind='none'; }
    }
    if (blinkManual!==null) {
      if (Math.abs(blink-blinkManual)<.0008) blink=blinkManual;
      else blink=approach(blink,blinkManual,blinkManual>blink?.016:.037);
      blinkPhase='override';blinkKind='override';priorBlinkManual=true;
    } else {
      if (priorBlinkManual) blinkRelease=blink-auto;
      priorBlinkManual=false;blinkRelease=approach(blinkRelease,0,.042);
      blink=clamp(auto+blinkRelease,0,1);
      if (blinkRelease>.005) blinkPhase='opening';
    }
    // Tear-film physiology: completed blinks replenish tearFilm -> 1.0; open eyelids thin exponentially (tau ~ 6.5 s).
    if (blink>=.92) {
      tearFilm=1.0; blinkWiped=true;
    } else if (blink>=.55) {
      tearFilm=Math.max(tearFilm, .65+.35*smooth01((blink-.55)/.37));
    } else {
      if (blinkWiped && blink<.15) blinkWiped=false;
      const basalFloor=clamp(.12+.22*delayedArousal,0,.45);
      tearFilm=basalFloor+(tearFilm-basalFloor)*Math.exp(-H/tearDecayTau);
    }
    meniscusWetness=clamp(.30+.48*tearFilm+.38*arousalDilation/Math.max(.1,arousalGainMm),0,1);
  }

  function advancePupil() {
    delayedLight=lightHistory[lightIndex]; lightHistory[lightIndex]=light; lightIndex=(lightIndex+1)%delayTicks;
    delayedArousal=arousalHistory[arousalIndex]; arousalHistory[arousalIndex]=arousal; arousalIndex=(arousalIndex+1)%arousalDelayTicks;

    // 1. Retinal illuminance reflex with asymmetric sphincter/dilator dynamics (~0.22 s vs ~0.88 s)
    pupilGoal=clamp(lightAdaptedPupil(delayedLight,age,fieldArea,mag),minPupil,maxPupil);
    const lightDelta=pupilGoal-pupilBase;
    pupilBase=approach(pupilBase,pupilGoal,lightDelta<0?tauConstriction:tauDilation);

    // 2. Near-triad / vergence accommodation miosis (up to -0.35 mm when target < 450 mm)
    vergenceMiosisGoal=target?nearVergenceMiosis(aim.distance):0;
    vergenceMiosis=approach(vergenceMiosis,vergenceMiosisGoal,.26);

    // 3. Autonomic sympathetic arousal dilation (~0.32 s latency, tau ~ 0.65 s, up to +0.65 mm)
    const arousalGoal=arousalGainMm*delayedArousal;
    arousalDilation=approach(arousalDilation,arousalGoal,tauArousal);

    pupilCompositeGoal=clamp(pupilGoal+vergenceMiosisGoal+arousalGoal,minPupil,maxPupil);
    const netChange=pupilCompositeGoal-(pupilBase+vergenceMiosis+arousalDilation);
    pupilMode=Math.abs(netChange)<.035?'steady':netChange<0?'constricting':'dilating';

    // 4. Dual-frequency physiological hippus micro-oscillation
    const hippus=hippusGain*(.67*Math.sin(2*Math.PI*.32*t+ph1)+.33*Math.sin(2*Math.PI*.51*t+ph2));
    const automatic=clamp(pupilBase+vergenceMiosis+arousalDilation+hippus,minPupil,maxPupil);

    if (pupilManual!==null) {
      pupil=approach(pupil,pupilManual,.040);
      if (Math.abs(pupil-pupilManual)<.0005) pupil=pupilManual;
      pupilMode='override';priorPupilManual=true;
    } else {
      if (priorPupilManual) pupilRelease=pupil-automatic;
      priorPupilManual=false;pupilRelease=approach(pupilRelease,0,.33);
      pupil=clamp(automatic+pupilRelease,minPupil,maxPupil);
    }
  }

  function tick() {
    t=(++ticks)/HZ;moveEye();advanceLid();fixation();advancePupil();
    const oldYaw=yaw,oldPitch=pitch;
    yaw=clamp(baseYaw+driftX+microX,-(options.maxYaw??48*RAD),options.maxYaw??48*RAD);
    pitch=clamp(basePitch+driftY+microY,options.minPitch??-42*RAD,options.maxPitch??34*RAD);
    speed=Math.hypot((yaw-oldYaw)*Math.cos((oldPitch+pitch)*.5),pitch-oldPitch)*HZ;
  }

  function getState() {
    return {time:t,yaw,pitch,direction:aimDirection(yaw,pitch),blink,pupilDiameter:pupil,
      state:mode,paused,angularSpeed:speed,targetYaw:aim.yaw,targetPitch:aim.pitch,targetReachable:aim.reachable,
      saccadeCount:saccades,microSaccade:!!micro,microSaccadeCount:micros,blinkPhase,blinkKind,blinkCount,
      pupilPhase:pupilMode,pupilTargetDiameter:pupilCompositeGoal,delayedLuminance:delayedLight,
      arousal,arousalDilation,vergenceMiosis,tearFilm,meniscusWetness,
      cognitiveMode,restraint,gazeAverted:aversionActive};
  }

  // A frozen-frame edit changes only the inspected organ. An omitted channel
  // retains its current value. Null releases it smoothly on the next live tick.
  function setOverrides(changes={}) {
    for (const name of ['blinkOverride','pupilOverride']) {
      if (changes[name]!=null && !Number.isFinite(changes[name])) {
        throw TypeError(name+' must be finite or null');
      }
    }
    if ('blinkOverride' in changes) {
      if (Number.isFinite(changes.blinkOverride)) {
        blink=blinkManual=clamp(changes.blinkOverride,0,1);
        priorBlinkManual=true;blinkRelease=0;blinkPhase='override';blinkKind='override';
      } else {
        blinkManual=null;
        if (priorBlinkManual) { blinkPhase='held';blinkKind='none'; }
      }
    }
    if ('pupilOverride' in changes) {
      if (Number.isFinite(changes.pupilOverride)) {
        pupil=pupilManual=clamp(changes.pupilOverride,minPupil,maxPupil);
        priorPupilManual=true;pupilRelease=0;pupilMode='override';
      } else {
        pupilManual=null;
        if (priorPupilManual) pupilMode='held';
      }
    }
    return getState();
  }

  function step(dt,input={}) {
    if (!Number.isFinite(dt)||dt<0) throw RangeError('Elapsed seconds must be non-negative and finite');
    paused=!!input.paused;
    if (paused) return getState();
    if ('eyeCenter' in input) {
      if (!vector(input.eyeCenter)) throw TypeError('Eye centre must be a finite head-local XYZ point');
      eyeCenter=[input.eyeCenter[0],input.eyeCenter[1],input.eyeCenter[2]];
    }
    if ('target' in input) signalTarget(input.target);
    aim=solveEyeAim(target,eyeCenter,options);
    age=finite(input.age,age);light=Math.max(.0001,finite(input.luminance,light));
    if ('arousal' in input) arousal=clamp(finite(input.arousal,0),0,1);
    if ('restraint' in input) restraint=clamp(finite(input.restraint,0),0,1);
    if ('cognitiveState' in input) {
      const nextMode=input.cognitiveState==null?'neutral':String(input.cognitiveState).toLowerCase();
      if (!COGNITIVE_STATES.has(nextMode)) throw RangeError('Invalid cognitiveState: '+input.cognitiveState);
      if (nextMode!==cognitiveMode) {
        cognitiveMode=nextMode;
        if (nextMode==='thinking') nextAversionCheck=t;
      }
    }
    blinkManual=Number.isFinite(input.blinkOverride)?clamp(input.blinkOverride,0,1):null;
    pupilManual=Number.isFinite(input.pupilOverride)?clamp(input.pupilOverride,minPupil,maxPupil):null;
    // Identical input events drive the same physiological ticks at 24, 30, 60 or 144 Hz.
    accumulator+=dt;
    const count=Math.floor(accumulator*HZ+1e-9);
    accumulator=Math.max(0,accumulator-count/HZ);
    for(let i=0;i<count;i++) tick();
    return getState();
  }
  reset();
  return {step,reset,getState,setOverrides};
}
