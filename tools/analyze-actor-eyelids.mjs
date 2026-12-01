import {mkdir,readFile,writeFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {chromium} from 'playwright-core'
import {build} from 'esbuild'

const base=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const out=path.resolve(base,process.argv[2]||'.cache/actor-lid-bridge-v5/first')
const sheet=process.argv.includes('--sheet'),layers=process.argv.includes('--layers')
const benchmark=process.argv.includes('--bench')
const integration=process.argv.includes('--integration')
const hash=bytes=>createHash('sha256').update(bytes).digest('hex')
await mkdir(out,{recursive:true})
const original=(await readFile(path.join(base,'web/studio.js'),'utf8')).replace(/detail\.eyelids=await attachActorLidBridgeV5\([^\n]+/,'detail.eyelids=null')
const withBridge=`import {attachActorLidBridgeV5 as attachPrivateFit} from './ocular/actor-lid-bridge-v5.js'
import {checkKnotMidpoints} from '../tools/actor-lid-contact-check.mjs'
import {loadSkinMaps} from './ocular/skin-maps.js'
import {loadSkinField} from './ocular/skin-field.js'
import {loadPeriocularRelief} from './ocular/periocular-relief.js'
`+(sheet?"import {createLidSheetCandidate as privateSheetFactory} from './ocular/lid-sheet-v5.js'\n":'')+original
  .replace("const detail=which==='detail'?await loadDetailedActor(group):null",`const detail=which==='detail'?await loadDetailedActor(group):null
      if(detail){
        const shared=await Promise.all([loadSkinMaps(THREE),loadSkinField(THREE),loadPeriocularRelief(THREE)]).then(([m,identityField,periocular])=>Object.assign(m,{identityField,periocular}))
        const watched={};for(const [name,texture] of Object.entries({pigment:shared.pigment,relief:shared.relief,identity:shared.identityField.texture,scan:shared.periocular.texture,actor:group.getObjectByName('DH_Skin').material.map})){
          watched[name]=0;texture.addEventListener('dispose',()=>watched[name]++)
        }
        detail.privateLids=await attachPrivateFit(group,detail.ocular,{skinMaps:shared,${sheet?'sheetFactory:privateSheetFactory':''}})
        window.__lidFit={
          enable(value){detail.privateLids.setEnabled(value);pose(null)},
          solver(value){detail.privateLids.setSolver(value);pose(null)},
          read(){return detail.privateLids.getStats()},
          pixels(){
            const d=document.getElementById('detail-blink');d.value=.52;document.getElementById('detail-pupil').value=.3;d.dispatchEvent(new Event('input'))
            for(let i=0;i<4;i++)pose({dt:1/30})
            renderer.render(scene,camera);return canvas.toDataURL('image/png').split(',')[1]
          },
          restoreCycle(){
            this.enable(false);const before=this.pixels()
            this.enable(true);const during=this.pixels()
            this.enable(false);const after=this.pixels()
            const disposed=this.disposeShared(),cleaned=this.pixels()
            return {before,during,after,cleaned,disposed}
          },
          edgeMatch(on){
            group.traverse(o=>{if(o.isMesh&&o.material?.userData.graftSurface)o.material.userData.graftSurface.match.value=on?1:0})
          },
          modes(){
            detail.privateLids.update()
            const e=detail.ocular.eyes[0],raw=group.getObjectByName('DH_Skin'),proxy=group.getObjectByName('Actor face with two fitted ocular apertures')
            const skin=group.getObjectByName('Fitted lid tissue Left').children.find(m=>m.geometry.hasAttribute('skinBind'))
            return {stats:detail.privateLids.getStats(),graphEnabled:detail.graphEnabled,master:raw.visible,proxy:proxy.visible,legacyLashes:group.getObjectByName('DH_Lashes_Upper_Left').visible,
              graft:skin.parent.visible,proxyWire:proxy.material.wireframe,skinWire:skin.material.wireframe,actorNormal:!!raw.material.normalMap,proxyNormal:!!proxy.material.normalMap,
              skinNormal:!!skin.material.normalMap,graftMicro:skin.material.userData.graftSurface.pores.value,legacyOptics:e.old.mesh.material===e.old.material}
          },
          contact(){return checkKnotMidpoints(group,detail.ocular,detail.privateLids)},
          disposeShared(){detail.privateLids.dispose();detail.privateLids=null;return {...watched}},
          frames(){return detail.graph?.stats.frames},
          layer(name){
            group.traverse(o=>{if(o.isMesh){
              let match=name&&o.name.toLowerCase().includes(name)
              if(name==='trim-face')match=o.name==='Actor face with two fitted ocular apertures'
              if(name==='graftskin')match=/fitted (left|right)$/i.test(o.name)&&o.geometry.hasAttribute('skinBind')
              if(name==='globe')match=o.name==='Analytic anterior cornea'||o.name.startsWith('DH_Sclera_')
              o.layers.set(match?1:0)
            }})
          },
          benchmark(mode,kind,iterations){
            detail.privateLids.setEnabled(mode!=='original');if(mode!=='original')detail.privateLids.setSolver(mode)
            ocularManual=true
            const whole=[],bridge=[]
            for(let i=-8;i<iterations;i++){
              const t=i/Math.max(1,iterations-1)
              const blink=kind==='small'?.43+.020*Math.sin(i*.128):.5-.5*Math.cos(t*Math.PI*3)
              const yaw=kind==='small'?.100+.032*Math.sin(i*.102):.60*Math.sin(t*Math.PI*2)
              const pitch=kind==='small'?.087+.020*Math.sin(i*.079):.55*Math.cos(t*Math.PI*3)
              for(const side of ['Left','Right']){
                const horizontal=yaw*(side==='Left'?1:-1)
                for(const [k,v] of [['eyeBlink',blink],['eyeLookOut',Math.max(0,horizontal)],['eyeLookIn',Math.max(0,-horizontal)],['eyeLookUp',Math.max(0,pitch)],['eyeLookDown',Math.max(0,-pitch)]])calibration[meta.face.indexOf(k+side)]=v
              }
              const start=performance.now();pose(null);const ms=performance.now()-start
              if(i>=0){whole.push(ms);bridge.push(window.__lidBridgeMs)}
            }
            const stat=xs=>{const a=xs.toSorted((a,b)=>a-b),pct=p=>a[Math.min(a.length-1,Math.round((a.length-1)*p))];return {n:a.length,p50:pct(.5),p95:pct(.95),max:a.at(-1),mean:xs.reduce((u,v)=>u+v,0)/xs.length}}
            return {scenePoseMs:stat(whole),additionalBridgeMs:stat(bridge)}
          },
          compare(f,z,h){
            detail.privateLids.setEnabled(true);ocularManual=true;calibration.fill(0)
            for(const side of ['Left','Right']){
              const x=z*(side==='Left'?1:-1)
              for(const [k,v] of [['eyeBlink',f],['eyeLookOut',Math.max(0,x)],['eyeLookIn',Math.max(0,-x)],['eyeLookUp',Math.max(0,h)],['eyeLookDown',Math.max(0,-h)]])calibration[meta.face.indexOf(k+side)]=v
            }
            detail.privateLids.setSolver('exact');pose(null)
            const parts=[];group.traverse(o=>{if(o.isMesh&&o.name.endsWith(' / fitted Left'))parts.push([o,o.geometry.attributes.position.array.slice()])})
            detail.privateLids.setSolver('cached');pose(null)
            const groups={skin:[],margin:[],lashes:[],wetTissue:[]}
            for(const [o,expected] of parts){
              const g=o.geometry.hasAttribute('skinBind')?groups.skin:o.name.includes('palpebral margin')?groups.margin:o.name.includes('cilia')?groups.lashes:groups.wetTissue
              const now=o.geometry.attributes.position.array
              for(let i=0;i<now.length;i+=3)g.push(Math.hypot(now[i]-expected[i],now[i+1]-expected[i+1],now[i+2]-expected[i+2]))
            }
            return Object.fromEntries(Object.entries(groups).map(([name,vs])=>{vs.sort((a,b)=>a-b);return [name,{vertices:vs.length,rmsMm:Math.sqrt(vs.reduce((s,v)=>s+v*v,0)/vs.length),p95Mm:vs[Math.floor(.95*vs.length)],maxMm:vs.at(-1)}]}))
          },
          originCheck(){
            group.updateMatrixWorld(true)
            return detail.ocular.eyes.map(e=>{
              const s=group.getObjectByName('Fitted lid tissue '+e.old.side)
              const p=new THREE.Vector3().setFromMatrixPosition(s.matrixWorld)
              const q=new THREE.Vector3().setFromMatrixPosition(e.local)
              return {side:e.old.side,errorMm:p.distanceTo(q)*1000,world:p.toArray()}
            })
          }
        }
      }`)
  .replace('updateActorOcular(a.detail.ocular)','updateActorOcular(a.detail.ocular);const graftStart=performance.now();a.detail.privateLids?.update();window.__lidBridgeMs=performance.now()-graftStart')
const archivedBundle=path.join(out,'studio-private.bundle.js')
const from=process.argv.find(arg=>arg.startsWith('--bundle='))?.slice(9)
const replay=from?path.resolve(base,from):process.argv.includes('--replay')?archivedBundle:null
const bundled=replay?await readFile(replay):(await build({stdin:{contents:withBridge,sourcefile:'studio-private-v5.js',resolveDir:path.join(base,'web')},
  bundle:true,format:'esm',write:false,logLevel:'silent'})).outputFiles[0].contents
const prior=replay?JSON.parse(await readFile(path.join(path.dirname(replay),'check.json'),'utf8')):null
if(prior&&prior.bundleSha256!==hash(bundled))throw Error('Archived bundle does not match its recorded SHA-256')
if(!replay)await writeFile(archivedBundle,bundled)
const sourceHashes=prior?.sourceHashes??Object.fromEntries(await Promise.all(['actor-lid-bridge-v5','anatomy','hair',...(sheet?['lid-sheet-v5']:[])].map(async n=>[n,hash(await readFile(path.join(base,'web/ocular',n+'.js')))])))
const report={date:new Date().toISOString(),sheet:prior?.sheet??sheet,sourceHashes,bundleSha256:hash(bundled),source:'Private esbuild route, served assets unchanged',
  assetSha256:hash(await readFile(path.join(base,'assets/detailed-actor.glb'))),frames:{},pageErrors:[],shaderErrors:[]}
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11']})
const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:1})
page.on('pageerror',e=>report.pageErrors.push(String(e)))
page.on('console',m=>{const t=m.text();if((m.type()==='error'||t.includes('VALIDATE_STATUS false'))&&!t.includes('Failed to load resource'))report.shaderErrors.push(t.slice(0,6500))})
try{
  await page.route('**/web/studio.bundle.js',r=>r.fulfill({body:Buffer.from(bundled),contentType:'text/javascript'}))
  await page.goto('http://127.0.0.1:8764/?view=detail&export=1',{waitUntil:'networkidle',timeout:100000})
  await page.waitForFunction(()=>window.actorStudio?.stats.state==='ready'&&window.__lidFit,null,{timeout:65000})
  for(const [name,focus,blink,side] of [['face','head',0,false],['open','leftEye',0,false],['half','leftEye',.5,false],['closed','leftEye',1,false],['oblique','leftEye',.35,true]]){
    for(const on of [false,true]){
      await page.evaluate(({on,focus,blink,side})=>{
        const a=window.actorStudio;window.__lidFit.enable(on)
        const btn=document.getElementById('detail-angle')
        if((btn.getAttribute('aria-pressed')==='true')!==side)btn.click()
        a.focus(focus)
        const range=document.getElementById('detail-blink');range.value=blink;range.dispatchEvent(new Event('input'))
      },{on,focus,blink,side})
      await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))))
      const file=name+(on?'-graft':'-original')+'.png'
      const bytes=await page.locator('#canvas').screenshot({path:path.join(out,file),style:'.view-controls,.detail-cameras{visibility:hidden!important}'})
      report.frames[file]={focus,blink,side,enabled:on,sha256:hash(bytes)}
    }
  }
  report.graft=await page.evaluate(()=>window.__lidFit.read())
  for(const b of [.5,1]){
    await page.evaluate(blink=>{
      const btn=document.getElementById('detail-angle');if(btn.getAttribute('aria-pressed')==='true')btn.click()
      window.actorStudio.focus('leftEye');const r=document.getElementById('detail-blink');r.value=blink;r.dispatchEvent(new Event('input'))
    },b)
    for(const kind of ['','globe']){
      await page.evaluate(k=>window.__lidFit.layer(k),kind)
      await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))))
      await page.locator('#canvas').screenshot({path:path.join(out,'probe-'+b+'-'+(kind||'all')+'.png'),style:'.view-controls,.detail-cameras{visibility:hidden!important}'})
    }
    await page.evaluate(()=>window.__lidFit.layer(''))
  }
  if(layers){
    await page.evaluate(()=>{
      const btn=document.getElementById('detail-angle');if(btn.getAttribute('aria-pressed')==='true')btn.click()
      window.actorStudio.focus('leftEye');const r=document.getElementById('detail-blink');r.value=.5;r.dispatchEvent(new Event('input'))
    })
    for(const kind of ['','dh_sclera','analytic anterior','meniscus','palpebral margin','canthus','conjunctiva','cilia','trim-face','graftskin']){
      await page.evaluate(k=>window.__lidFit.layer(k),kind)
      await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))))
      await page.locator('#canvas').screenshot({path:path.join(out,'layer-'+(kind||'all')+'.png'),style:'.view-controls,.detail-cameras{visibility:hidden!important}'})
    }
    await page.evaluate(()=>window.__lidFit.layer(''))
  }
  report.motion=await page.evaluate(()=>{
    window.__lidFit.enable(true)
    return [0,.45,1.1,2.0].map(t=>{window.actorStudio.sampleFrame(t);return {seconds:t,graphFrames:window.__lidFit.frames(),anchors:window.__lidFit.originCheck()}})
  })
  if(benchmark){
    report.cpu={scope:'CPU synchronous pose API, two eyes, after 8 warmup calls per distribution. Includes named face channels, head transforms, graph decoder and original optics. No GPU render/readback or network in timed calls.',runs:{}}
    for(const kind of ['small','full'])for(const mode of ['original','cached','exact']){
      report.cpu.runs[kind+'-'+mode]=await page.evaluate(({kind,mode})=>window.__lidFit.benchmark(mode,kind,72),{kind,mode})
    }
    report.cacheAccuracy=[]
    for(const [b,x,y] of [[0,0,0],[.5,0,0],[1,0,0],[.47,.3,.4],[.9,-.56,-.42]]){
      const groups=await page.evaluate(a=>window.__lidFit.compare(...a),[b,x,y]);report.cacheAccuracy.push({blink:b,lookControl:[x,y],groups})
    }
    report.graftAfterBenchmark=await page.evaluate(()=>window.__lidFit.read())
  }
  if(integration){
    await page.evaluate(()=>{
      const btn=document.getElementById('detail-angle');if(btn.getAttribute('aria-pressed')==='true')btn.click()
      window.actorStudio.focus('leftEye');window.__lidFit.enable(true)
    })
    report.contact=await page.evaluate(()=>window.__lidFit.contact())
    const snap=async name=>{
      const bytes=Buffer.from(await page.evaluate(()=>window.__lidFit.pixels()),'base64')
      await writeFile(path.join(out,name+'.png'),bytes);return hash(bytes)
    }
    await page.evaluate(()=>window.__lidFit.edgeMatch(false));await snap('seam-disabled')
    await page.evaluate(()=>window.__lidFit.edgeMatch(true));await snap('seam-matched')
    const controls={}
    for(const name of ['detail-wire','detail-pores','detail-optics','detail-ocular','detail-graph']){
      const result=await page.evaluate(id=>{
        const el=document.getElementById(id),before=el.checked;el.checked=!before;el.dispatchEvent(new Event('change'))
        const toggled=window.__lidFit.modes();el.checked=before;el.dispatchEvent(new Event('change'))
        return {toggled,restored:window.__lidFit.modes()}
      },name)
      controls[name]=result
    }
    report.controls=controls
    const cycle=await page.evaluate(()=>window.__lidFit.restoreCycle()),digests={}
    for(const [key,name] of Object.entries({before:'before',during:'graft',after:'after',cleaned:'disposed'})){
      const bytes=Buffer.from(cycle[key],'base64');digests[key]=hash(bytes);await writeFile(path.join(out,'restore-'+name+'.png'),bytes)
    }
    const {before,during,after,cleaned}=digests
    report.sharedDispose=cycle.disposed
    report.restore={before,during,after,cleaned,byteIdentical:before===after,disposeByteIdentical:after===cleaned,changedWhileEnabled:before!==during}
    const c=controls
    report.integrationPass={
      originalPixelsRestored:report.restore.byteIdentical&&report.restore.changedWhileEnabled,
      borrowedTexturesRetained:Object.values(report.sharedDispose).every(v=>v===0),
      eyeTogglesRespectOriginal:['detail-optics','detail-ocular'].every(k=>c[k].toggled.master&&c[k].toggled.legacyLashes&&!c[k].toggled.graft&&!c[k].restored.master&&c[k].restored.graft),
      wireframe:c['detail-wire'].toggled.skinWire&&c['detail-wire'].toggled.proxyWire&&!c['detail-wire'].restored.skinWire,
      pores:!c['detail-pores'].toggled.proxyNormal&&!c['detail-pores'].toggled.skinNormal&&c['detail-pores'].toggled.graftMicro===0&&c['detail-pores'].restored.graftMicro===1,
      graph:!c['detail-graph'].toggled.graphEnabled&&c['detail-graph'].restored.graphEnabled&&c['detail-graph'].restored.graft,
      noMeasuredIntersections:Object.values(report.contact.groups).every(g=>g.samples>0&&g.minMm>0),
      headSocketMotion:report.motion.every(f=>f.anchors.every(a=>a.errorMm<.001))&&Math.abs(report.motion[0].anchors[0].world[2]-report.motion[2].anchors[0].world[2])>.005
    }
    if(Object.values(report.integrationPass).some(p=>!p))throw Error('A measured integration regression failed')
  }
  report.renderer=(await page.evaluate(()=>window.actorStudio.sceneStats())).renderer
  if(report.pageErrors.length||report.shaderErrors.length)throw Error('Browser or shader errors')
}catch(e){report.failure=String(e);report.stage=await page.locator('#status').innerText().catch(()=>null);process.exitCode=1}
finally{await browser.close();await writeFile(path.join(out,'check.json'),JSON.stringify(report,null,2))}
console.log(JSON.stringify({out,frames:Object.keys(report.frames).length,errors:report.pageErrors,shader:report.shaderErrors.map(s=>s.slice(0,500)),failure:report.failure,stage:report.stage,graft:report.graft}))
