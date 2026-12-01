import fs from 'node:fs/promises'
import http from 'node:http'
import path from 'node:path'
import {build} from 'esbuild'
import {chromium} from 'playwright-core'
import {requireWritableEyelidOutput} from './eyelid-archive.mjs'

const project=process.cwd()
const output=path.resolve(process.argv[2]??'.cache/eyelid-v5')
requireWritableEyelidOutput(project,output)
await fs.mkdir(output,{recursive:true})
const labSource=await fs.readFile(path.join(project,'web/eye-lab.js'),'utf8')
const standalone=`
import './web/eye-lab.js';
import * as T from 'three';
import {createLidSheetCandidate} from './web/ocular/lid-sheet-v5.js';
const first=window.eyeLab.eyes[0].anatomy;
const sheet=createLidSheetCandidate(T,first);
const update=first.setPose.bind(first);
first.setPose=pose=>{update(pose);sheet.update(pose)};
`
const native=/from\s*['"][^'"]*lid-sheet-v5/.test(labSource)
const content=native?"import './web/eye-lab.js'":standalone
const bundle=(await build({stdin:{contents:content,resolveDir:project},bundle:true,
  format:'esm',target:'es2022',write:false})).outputFiles[0].contents
const mime={'.html':'text/html; charset=utf-8','.css':'text/css','.png':'image/png',
  '.jpg':'image/jpeg','.json':'application/json'}
const server=http.createServer(async(req,res)=>{
  const pathname=new URL(req.url,'http://localhost').pathname
  if(pathname==='/web/eye-lab.bundle.js'){
    res.setHeader('content-type','text/javascript');res.end(bundle);return
  }
  const allowed=pathname==='/web/eye-lab.html'||pathname==='/web/eye-lab.css'||
    pathname.startsWith('/assets/detail/ocular/')
  if(!allowed){res.writeHead(404);res.end();return}
  try{
    const file=await fs.readFile(path.join(project,pathname))
    res.setHeader('content-type',mime[path.extname(pathname)]??'application/octet-stream');res.end(file)
  }catch{res.writeHead(404);res.end()}
})
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
const browser=await chromium.launch({headless:true,
  executablePath:process.env.CHROME_PATH??'C:/Program Files/Google/Chrome/Application/chrome.exe',
  args:['--use-angle=d3d11']})
try{
  const page=await browser.newPage({viewport:{width:1280,height:840}})
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+new URL(r.url()).pathname)})
  await page.goto('http://127.0.0.1:'+server.address().port+'/web/eye-lab.html')
  await page.waitForFunction(()=>window.eyeLab?.ready,null,{timeout:60000})
  await page.evaluate(()=>{
    const lab=window.eyeLab
    lab.setAutomation(true)
    lab.set({view:'front',manual:true,pupil:3.4,blink:0,gaze:'fixed',target:[0,0,650],luminance:64,lightAngle:-35})
    lab.step(1.2);lab.set({paused:true})
  })
  const views=[
    ['open',0,'front',-35],['half',.5,'front',-35],['closed',1,'front',-35],
    ['oblique',0,'side',-35],['openRaking',0,'side',45],['halfRaking',.5,'side',45],
    ['raking',1,'side',62],
  ]
  for(const [name,blink,view,lightAngle] of views){
    await page.evaluate(p=>{window.eyeLab.set(p);window.eyeLab.render()},{blink,view,lightAngle})
    await page.locator('canvas').screenshot({path:path.join(output,'material-'+name+'.png')})
  }
  if(errors.length)throw Error(errors.join('\n'))
  console.log(JSON.stringify({renders:views.length,implementation:native?'native':'isolated modifier',errors}))
}finally{await browser.close();server.close()}
