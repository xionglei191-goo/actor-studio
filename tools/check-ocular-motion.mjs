// Run with: node tools/check-ocular-motion.mjs
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import {
  createPhysiology, lightAdaptedPupil, solveBinocularTarget, solveEyeAim, transformTargetToHead,
} from '../web/ocular/physiology.js';

const DEG=180/Math.PI,H=1/240;
const controlled={seed:211,fixation:false,spontaneousBlinks:false,hippusAmplitude:0};
const median=a=>a.slice().sort((x,y)=>x-y)[Math.floor(a.length/2)];
const vdist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
function atAngle(degrees) { return [700*Math.tan(degrees/DEG),0,700]; }

function trajectory(fps) {
  const eye=createPhysiology({seed:7535,initialLuminance:8});
  const samples=[];
  for(let s=0;s<10;s++) {
    const target=s<2?[0,0,700]:s<4?[160,37,700]:s<6?[-210,-35,510]:s<8?[0,0,580]:null;
    for(let i=0;i<fps;i++) {
      const snap=eye.step(1/fps,{target,eyeCenter:[22,0,0],luminance:s<3?8:s<7?210:1,age:38});
      if ((i+1)%(fps/6)===0) samples.push(snap);
    }
  }
  return samples;
}
const reference=trajectory(60), rateDifference={};
for(const rate of [24,30,60,120,144]) {
  const test=trajectory(rate);
  let max=0;
  for(let i=0;i<reference.length;i++) {
    const a=reference[i],b=test[i];
    for(const k of ['yaw','pitch','blink','pupilDiameter','time']) max=Math.max(max,Math.abs(a[k]-b[k]));
    for(const k of ['state','blinkPhase','saccadeCount','blinkCount','microSaccadeCount']) assert.equal(a[k],b[k]);
  }
  assert.ok(max<1e-10);
  rateDifference[rate]=max;
}

function velocityTrial(amplitude) {
  const e=createPhysiology(controlled); e.step(1,{target:atAngle(0)});
  const rows=[];
  for(let i=0;i<150;i++) rows.push(e.step(H,{target:atAngle(amplitude)}));
  const first=rows.findIndex(x=>x.state==='saccade');
  const last=rows.findLastIndex(x=>x.state==='saccade');
  const rates=rows.map(x=>x.angularSpeed*DEG);
  const peak=Math.max(...rates),peakFrame=rates.indexOf(peak);
  assert.ok(first>0 && last>first && peakFrame>first && peakFrame<last);
  assert.ok(rates[first]<.1 && rates[rows.length-1]<.01);
  assert.ok(rows.every((v,i)=>i===0||v.yaw+1e-12>=rows[i-1].yaw));
  assert.ok(Math.abs(rows.at(-1).yaw*DEG-amplitude)<.001);
  return {latencySeconds:(first+1)*H,saccadeSeconds:(last-first+1)*H,peakDegreesPerSecond:peak,
    settledErrorDegrees:Math.abs(rows.at(-1).yaw*DEG-amplitude)};
}
const saccades=Object.fromEntries([3,18,30].map(a=>[a,velocityTrial(a)]));
assert.ok(saccades[30].saccadeSeconds>saccades[18].saccadeSeconds&&saccades[18].saccadeSeconds>saccades[3].saccadeSeconds);
assert.ok(saccades[30].peakDegreesPerSecond>saccades[18].peakDegreesPerSecond&&saccades[18].peakDegreesPerSecond>saccades[3].peakDegreesPerSecond);

const target=[120,35,680], left=[32,0,0], right=[-32,0,0];
const pair=solveBinocularTarget(target,left,right);
assert.ok(pair.reachable);
function intersectPlane(center,direction,z) {
  const t=(z-center[2])/direction[2];
  return center.map((x,i)=>x+direction[i]*t);
}
const binocularErrors=[left,right].map(center=>{
  const e=createPhysiology(controlled);
  e.step(1.2,{target,eyeCenter:center});
  return vdist(intersectPlane(center,e.getState().direction,target[2]),target);
});
assert.ok(Math.max(...binocularErrors)<1e-7);
assert.ok(!solveEyeAim([200,0,-500]).reachable);
const a=30/DEG,c=Math.cos(a),si=Math.sin(a),tr=[24,-13,105];
const world=[c*target[0]+si*target[2]+tr[0],target[1]+tr[1],-si*target[0]+c*target[2]+tr[2]];
const inverse=[c,0,si,0,0,1,0,0,-si,0,c,0,-c*tr[0]+si*tr[2],-tr[1],-si*tr[0]-c*tr[2],1];
const headInverseError=vdist(transformTargetToHead(world,inverse),target);
assert.ok(headInverseError<1e-9);

const measuring=createPhysiology({seed:529,initialLuminance:12});
let oldCount=0,event=null;
const events=[],offset=[],pupils=[];
for(let i=0;i<150*240;i++) {
  const q=measuring.step(H,{target:[0,0,800],luminance:12});
  offset.push(Math.hypot(q.yaw,q.pitch)*DEG);pupils.push(q.pupilDiameter);
  if(q.blinkCount!==oldCount) {
    event={time:q.time,peak:0};events.push(event);oldCount=q.blinkCount;
  }
  if(event) event.peak=Math.max(event.peak,q.blink);
}
const intervals=events.slice(1).map((e,i)=>e.time-events[i].time);
const partial=events.filter(e=>e.peak>.2&&e.peak<.95).length;
const complete=events.filter(e=>e.peak>.99).length;
const maxDrift=Math.max(...offset), hippusRange=Math.max(...pupils)-Math.min(...pupils);
assert.ok(events.length>12&&partial>0&&complete>5);
assert.ok(Math.max(...intervals)-Math.min(...intervals)>1&&Math.min(...intervals)>=1.04);
assert.ok(measuring.getState().microSaccadeCount>20&&maxDrift>.035&&maxDrift<.4);
assert.ok(hippusRange>.008&&hippusRange<.09);

const l=createPhysiology({seed:72}), r=createPhysiology({seed:72});
let coupling=0, maxBilateralLidDifference=0, oldLeft=0;
for(let i=0;i<24*120;i++) {
  const dest=atAngle((Math.floor(i/240)%2?1:-1)*23),lh=l.step(1/120,{target:dest,eyeCenter:left});
  const rh=r.step(1/120,{target:dest,eyeCenter:right});
  maxBilateralLidDifference=Math.max(maxBilateralLidDifference,Math.abs(lh.blink-rh.blink));
  if(lh.blinkCount!==oldLeft) { if(lh.blinkKind==='gaze-shift')coupling++;oldLeft=lh.blinkCount; }
}
assert.ok(coupling>0&&maxBilateralLidDifference<1e-12);

const p=createPhysiology({...controlled,initialLuminance:1});
p.step(2,{luminance:1});
function respond(light) {
  const start=p.getState().pupilDiameter;
  const goal=lightAdaptedPupil(light);
  let first=null,half=null;
  for(let i=0;i<6*240;i++) {
    const x=p.step(H,{luminance:light});
    if(first===null&&Math.abs(x.pupilDiameter-start)>.001) first=(i+1)*H;
    if(half===null&&Math.abs(x.pupilDiameter-start)>=Math.abs(goal-start)*.5)half=(i+1)*H;
  }
  return {startMm:start,targetMm:goal,finalMm:p.getState().pupilDiameter,firstChangeSeconds:first,halfResponseSeconds:half};
}
const constriction=respond(220),dilation=respond(1);
assert.ok(constriction.finalMm<constriction.startMm-.5 && dilation.finalMm>dilation.startMm+.5);
assert.ok(constriction.firstChangeSeconds>=.195&&constriction.firstChangeSeconds<.22);
assert.ok(dilation.halfResponseSeconds>constriction.halfResponseSeconds+.25);
assert.ok(lightAdaptedPupil(10,65)<lightAdaptedPupil(10,25));

const live=createPhysiology(controlled);
live.step(1,{target:atAngle(18),blinkOverride:1,pupilOverride:4.8});
const held=live.getState();assert.equal(held.blink,1);assert.equal(held.pupilDiameter,4.8);
const frozen=live.step(2,{paused:true});
assert.equal(held.time,frozen.time);assert.equal(held.yaw,frozen.yaw);assert.equal(held.blink,frozen.blink);
const released=live.step(H,{target:null});
assert.ok(released.yaw>0&&released.yaw<held.yaw&&released.blink>.8);
assert.ok(Math.abs(released.pupilDiameter-held.pupilDiameter)<.08);
live.step(1.85,{target:null}); const returned=live.getState();
assert.ok(Math.abs(returned.yaw)*DEG<.005&&returned.blink<.001);
const same=createPhysiology({seed:12}), replay=()=>same.step(2.7,{target:[144,12,650],luminance:20});
const first=replay();same.reset();assert.deepEqual(replay(),first);

const inspecting=createPhysiology({seed:49});
const beforeEdit=inspecting.step(.45,{target:[100,30,680]});
for(let i=0;i<36;i++) inspecting.setOverrides({blinkOverride:i/35,pupilOverride:2.2+3*i/35});
const edit=inspecting.setOverrides({pupilOverride:5.6});
assert.equal(edit.time,beforeEdit.time);assert.equal(edit.yaw,beforeEdit.yaw);assert.equal(edit.pitch,beforeEdit.pitch);
assert.equal(edit.blinkCount,beforeEdit.blinkCount);assert.equal(edit.microSaccadeCount,beforeEdit.microSaccadeCount);
assert.equal(edit.blink,1);assert.equal(edit.pupilDiameter,5.6);
assert.throws(()=>inspecting.setOverrides({blinkOverride:.4,pupilOverride:Infinity}),TypeError);
assert.deepEqual(inspecting.getState(),edit);
const unhold=inspecting.setOverrides({blinkOverride:null,pupilOverride:null});
assert.equal(unhold.blink,1);assert.equal(unhold.pupilDiameter,5.6);
const thaw=inspecting.step(H);
assert.ok(thaw.blink>.8&&thaw.blink<1&&Math.abs(thaw.pupilDiameter-edit.pupilDiameter)<.08);

const report={schema:'ocular.physiology.check.v1',
  sourceSha256:createHash('sha256').update(await readFile(new URL('../web/ocular/physiology.js',import.meta.url))).digest('hex'),
  units:'Angles in radians at the API. Distances and physical pupil diameter in millimetres. Luminance in cd/m2.',
  scope:'Deterministic physiological simulation and numerical checks. Parameters are engineering choices informed by human measurements; individual identity and emotion were not trained or validated.',
  sources:['https://doi.org/10.1016/0025-5564(75)90075-9','https://doi.org/10.1167/12.10.12',
    'https://pubmed.ncbi.nlm.nih.gov/7326222/','https://pubmed.ncbi.nlm.nih.gov/7813670/'],
  frameRateMaxNumericDifference:rateDifference,saccades,binocularTarget:target,vergenceDegrees:pair.vergence*DEG,
  binocularRayTargetErrorMm:binocularErrors,headInverseErrorMm:headInverseError,
  fixation:{seconds:150,microsaccades:measuring.getState().microSaccadeCount,maxOffsetDegrees:maxDrift,
    medianOffsetDegrees:median(offset),hippusPeakToPeakMm:hippusRange},
  blinks:{seconds:150,events:events.length,incomplete:partial,complete,minimumIntervalSeconds:Math.min(...intervals),
    medianIntervalSeconds:median(intervals),maximumIntervalSeconds:Math.max(...intervals),gazeShiftEventsInSeparate24s:coupling,
    maxBilateralDifferenceOnSharedCues:maxBilateralLidDifference},
  pupil:{constriction,dilation},pauseAndReturn:{frozenSimulatedSeconds:frozen.time-held.time,
    firstReleaseYawStepDegrees:Math.abs(held.yaw-released.yaw)*DEG,firstReleaseBlink:released.blink,
    finalYawDegrees:returned.yaw*DEG,finalBlink:returned.blink},
  frozenManualEdits:{edits:37,elapsedSeconds:edit.time-beforeEdit.time,yawDelta:edit.yaw-beforeEdit.yaw,
    pitchDelta:edit.pitch-beforeEdit.pitch,lastBlink:edit.blink,lastPupilMm:edit.pupilDiameter,firstReleasePupilMm:thaw.pupilDiameter},
  resetReproducible:true};
const location=fileURLToPath(new URL('../evidence/ocular-motion.json',import.meta.url));
await writeFile(location,JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify(report,null,2));
