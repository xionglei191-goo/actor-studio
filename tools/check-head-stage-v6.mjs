// Runtime checks use the installed head and a local control track. No remote TTS.
import { chromium } from 'playwright-core'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'

const track=process.env.ACTOR_CONTROL_TRACK
if(!track)throw Error('Set ACTOR_CONTROL_TRACK to the current reactive/frames.json')
const rows=JSON.parse(await readFile(track,'utf8')).filter(r=>r.clock.stage==='speaking')
const rig=JSON.parse(await readFile('assets/rig.json','utf8'))
const jaw=rig.face.indexOf('jawOpen')
const closure=rows.find(f=>f.l3_organs.bilabial_seal>=.65)
const opened=rows.reduce((best,x)=>x.l2_face[jaw]>best.l2_face[jaw]?x:best)
assert(closure&&opened.l2_face[jaw]>.3,'Expected both a seal and an open vowel')
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11']})
const errors=[],checked=[]
try{
  const page=await browser.newPage({viewport:{width:1320,height:930}})
  page.on('pageerror',e=>errors.push(String(e)))
  page.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+r.url())})
  const model='V10-DualPath-60Hz'
  // Isolate the renderer from any active microphone or speech service.
  await page.route('**/api/meta',route=>route.fulfill({json:{
    face:rig.face,joints:['Head',...rig.joints],fps:30,default:model,models:[model]
  }}))
  let sender
  await page.routeWebSocket('**/api/bioframe*',ws=>{sender=ws})
  await page.goto('http://127.0.0.1:8767/?identity=fitted-v6',{waitUntil:'domcontentloaded'})
  await page.waitForFunction(()=>window.headStage?.ready&&headStage.rig,null,{timeout:90000})
  const pupils=await page.evaluate(async()=>{
    headStage.setAutomation(true)
    const out=[]
    for(const pupil of [2,6]){
      await headStage.set({manual:true,blink:0,jaw:0,pupil})
      headStage.step()
      out.push(headStage.rig.optics.getStats().map(e=>e.optics.pupilDiameter))
    }
    await headStage.set({manual:false,pupil:null})
    headStage.setAutomation(false)
    return out
  })
  assert.deepEqual(pupils,[[2,2],[6,6]])
  for(const identity of ['fitted-v6','fitted','v9']){
    if(identity!=='fitted-v6')await page.evaluate(identity=>headStage.set({identity,view:'face'}),identity)
    for(const sample of [closure,opened,closure]){
      sender.send(JSON.stringify(sample))
      await page.waitForFunction(seq=>headStage.snapshot().bioframe.seq===seq,sample.seq)
      const pose=await page.evaluate(async()=>{
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
        const s=headStage.snapshot(),gl=headStage.renderer.getContext()
        return {name:s.settings.identity,soft:!!s.v9,face:s.face,lost:gl.isContextLost(),error:gl.getError(),
          gap:headStage.rig.expressions.getOralAperture().halfHeightMm}
      })
      assert.equal(pose.name,identity)
      assert.equal(pose.soft,identity==='v9')
      assert(!pose.lost&&pose.error===0)
      assert(Math.abs(pose.face[jaw]-sample.l2_face[jaw])<1e-5)
      if(!pose.soft)assert(sample===closure?pose.gap<.5:pose.gap>2)
    }
    checked.push(identity)
  }
  await page.evaluate(()=>headStage.set({identity:'source'}))
  assert(await page.evaluate(()=>headStage.ready&&!headStage.rig))
  await page.evaluate(()=>headStage.set({identity:'fitted',view:'eyes',manual:true,blink:.5}))
  assert(await page.evaluate(()=>headStage.ready&&!!headStage.rig&&!headStage.renderer.getContext().isContextLost()))
  assert.deepEqual(errors,[])
  console.log(JSON.stringify({checked,pupils,ready:true}))
} finally {await browser.close()}
