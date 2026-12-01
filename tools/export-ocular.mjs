import {chromium} from 'playwright-core'
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {writeFile,mkdir,readFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
await mkdir(path.join(root,'evidence'),{recursive:true})
const target=path.join(root,'evidence','ocular-demo.mp4'),fps=24,duration=12
const buildSha256=createHash('sha256').update(await readFile(path.join(root,'web/eye-lab.bundle.js'))).digest('hex')
const ffmpeg=spawn('F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe',['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-vcodec','png','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',target],{stdio:['pipe','ignore','pipe'],windowsHide:true})
let log='';ffmpeg.stderr.on('data',v=>log+=v)
const exit=once(ffmpeg,'exit')
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11']})
const page=await browser.newPage({viewport:{width:1080,height:1080},deviceScaleFactor:1}),errors=[]
page.on('pageerror',e=>errors.push(String(e)))
try{
  await page.goto('http://127.0.0.1:8764/web/eye-lab.html',{waitUntil:'networkidle'})
  await page.waitForFunction(()=>window.eyeLab?.ready)
  await page.addStyleTag({content:'header,aside,.viewbar,.caption{display:none!important}.layout{display:block;min-height:1080px}.viewport{width:1080px!important;height:1080px!important;min-height:1080px!important}'})
  await page.evaluate(()=>{window.eyeLab.setAutomation(true);window.eyeLab.set({view:'front',gaze:'fixed',manual:false,luminance:5});for(let i=0;i<120;i++)window.eyeLab.step(1/60)})
  const states=[]
  for(let frame=0;frame<fps*duration;frame++){
    const t=frame/fps
    const result=await page.evaluate(({t,fps})=>{
      const lab=window.eyeLab
      if(t>=2&&t<4)lab.set({luminance:500})
      if(t>=4&&t<6)lab.set({target:[140,38,650]})
      if(t>=6&&t<7){const phase=(t-6)/.45;lab.set({manual:true,blink:phase<=1?Math.sin(Math.PI*phase)**2:0,pupil:lab.snapshot().eyes[0].pose.pupilDiameter})}
      if(Math.abs(t-7)<1e-5){lab.set({view:'macro',gaze:'fixed',target:[0,0,650],manual:true,blink:0,pupil:3.5,luminance:63})}
      if(Math.abs(t-9)<1e-5){lab.set({view:'pair',target:[-160,20,650],manual:false})}
      lab.step(1/fps)
      return {png:document.querySelector('canvas').toDataURL('image/png').split(',')[1],state:Math.abs(t-Math.round(t))<1e-5?lab.snapshot():null}
    },{t,fps})
    if(result.state)states.push({t,...result.state})
    if(!ffmpeg.stdin.write(Buffer.from(result.png,'base64')))await once(ffmpeg.stdin,'drain')
    if(frame%48===0)process.stdout.write(`Rendered ${frame}/${fps*duration}\n`)
  }
  ffmpeg.stdin.end();const [code]=await exit;if(code)throw Error(`ffmpeg ${code}: ${log}`)
  await writeFile(path.join(root,'evidence','ocular-demo.json'),JSON.stringify({date:new Date().toISOString(),buildSha256,video:'ocular-demo.mp4',width:1080,height:1080,fps,duration,frames:fps*duration,description:'Physiological and optical calibration; light change, spatial gaze, controlled blink, iris close-up, coordinated binocular gaze. No learned emotion demonstration.',errors,states},null,2))
  if(errors.length)throw Error(errors.join('\n'))
  process.stdout.write(`Wrote ${target}\n`)
}finally{await browser.close();if(ffmpeg.exitCode===null)ffmpeg.kill()}
