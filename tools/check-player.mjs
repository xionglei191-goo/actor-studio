import {chromium} from 'playwright-core'
import {writeFile} from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const live=process.argv.includes('--live'),record=process.argv.includes('--record')
const browser=await chromium.launch({executablePath:process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless:true,args:['--autoplay-policy=no-user-gesture-required','--use-angle=swiftshader','--enable-unsafe-swiftshader']})
const page=await browser.newPage({viewport:{width:1280,height:820},deviceScaleFactor:1})
const errors=[]
page.on('pageerror',e=>errors.push(String(e)))
page.on('console',m=>{if(m.type()==='error'&&!m.text().startsWith('Failed to load resource:'))errors.push(m.text())})
page.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('/favicon.ico'))errors.push(`HTTP ${r.status()} ${r.url()}`)})
try{
  if(record)await page.addInitScript(()=>{
    const connect=AudioWorkletNode.prototype.connect
    AudioWorkletNode.prototype.connect=function(target,...args){
      if(target instanceof AudioDestinationNode){
        const sink=this.context.createMediaStreamDestination()
        connect.call(this,sink)
        const stream=document.getElementById('canvas').captureStream(30)
        for(const track of sink.stream.getAudioTracks())stream.addTrack(track)
        const recorder=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8,opus',videoBitsPerSecond:4500000})
        const parts=[]
        window.recorded=new Promise(resolve=>{
          recorder.ondataavailable=e=>parts.push(e.data)
          recorder.onstop=async()=>{
            const blob=new Blob(parts,{type:'video/webm'})
            const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.readAsDataURL(blob)
          }
        })
        recorder.start();window.finishRecording=()=>recorder.stop()
      }
      return connect.call(this,target,...args)
    }
  })
  await page.goto('http://127.0.0.1:8764/',{waitUntil:'networkidle'})
  await page.waitForFunction(()=>window.actorStudio?.stats.state==='ready',{},{timeout:30000})
  await page.screenshot({path:path.join(root,'evidence/studio.png')})
  if(live){
    await page.locator('#line').fill('今天终于见到你了。你一路还顺利吗？')
    await page.locator('#history').fill('她刚刚在门口见到久别重逢的朋友。')
  }
  await page.locator(live?'#play':'#sample').click()
  await page.waitForFunction(()=>window.actorStudio.stats.seconds>.47,{},{timeout:240000})
  await page.locator('#stage').screenshot({path:path.join(root,'evidence/portrait-speaking.png')})
  await page.waitForFunction(()=>window.actorStudio.stats.state==='done',{},{timeout:160000})
  const stats=await page.evaluate(()=>({...window.actorStudio.stats}))
  if(stats.frames<30||stats.painted<8)throw Error('Too few synchronized frames '+JSON.stringify(stats))
  if(record){
    const raw=await page.evaluate(async()=>{window.finishRecording();return await window.recorded})
    await writeFile(path.join(root,'evidence/portrait-live.webm'),Buffer.from(raw,'base64'))
  }
  await page.locator('#wide').click()
  await page.waitForFunction(()=>document.querySelector('#wide').getAttribute('aria-pressed')==='true')
  await page.locator('#stage').screenshot({path:path.join(root,'evidence/full-rig-player.png')})
  await page.locator('#sample').click()
  await page.waitForFunction(()=>window.actorStudio.stats.seconds>.15)
  await page.locator('#stop').click()
  if(!(await page.locator('#play').isEnabled()))throw Error('Stop did not release the player')
  await page.setViewportSize({width:390,height:800});await page.locator('#closeup').click()
  await page.waitForFunction(()=>document.querySelector('#closeup').getAttribute('aria-pressed')==='true')
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1))throw Error('Mobile page overflows')
  if(errors.length)throw Error(errors.join('\n'))
  const result={driver:live?'typed Mandarin over WebSocket':'bundled real performance',...stats,stop:true,mobile:true}
  await writeFile(path.join(root,live?'evidence/live-check.json':'evidence/player-check.json'),JSON.stringify(result,null,2))
  console.log(result)
}finally{await browser.close()}
