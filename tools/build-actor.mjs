import {readFile,writeFile,stat} from 'node:fs/promises';
import {createReadStream,existsSync} from 'node:fs';
import {createServer} from 'node:http';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFileSync} from 'node:child_process';
import {build} from 'esbuild';
import {chromium} from 'playwright-core';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const cache=path.join(root,'.cache');
const python=process.env.ACTOR_PYTHON||path.join(root,'.env/Scripts/python.exe');
const chrome=process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe';
const source=path.join(cache,'humanforge/assets/human');
if(!existsSync(path.join(source,'manifest.json'))) throw Error('Missing pinned HumanForge character assets');
execFileSync(python,[path.join(root,'tools/landmarks.py')],{stdio:'inherit'});
const bundle=await build({entryPoints:[path.join(root,'tools/fit-actor.ts')],bundle:true,format:'iife',write:false});
const routes=new Map([['/portrait',path.join(root,'reference/model.png')],['/units',path.join(cache,'faceunits01.zip')],
  ['/landmarks',path.join(cache,'portrait-landmarks.json')],['/baked',path.join(cache,'skin-fitted.png')]]);
const server=createServer(async(req,res)=>{
  try{
    const url=new URL(req.url,'http://localhost');
    if(url.pathname==='/'){res.setHeader('Content-Type','text/html');res.end('<script src="/app.js"></script>');return;}
    if(url.pathname==='/app.js'){res.setHeader('Content-Type','text/javascript');res.end(bundle.outputFiles[0].contents);return;}
    if(url.pathname==='/export'&&req.method==='POST'){
      const pieces=[];for await(const chunk of req)pieces.push(chunk);
      await writeFile(path.join(root,'assets/reference-actor.glb'),Buffer.concat(pieces));res.end('saved');return;
    }
    let file=routes.get(url.pathname);
    if(url.pathname.startsWith('/human/')){
      file=path.resolve(source,decodeURIComponent(url.pathname.slice(7)));
      if(!file.startsWith(source+path.sep))throw Error('Invalid path');
    }
    if(!file||!(await stat(file)).isFile())throw Error('Not found');
    createReadStream(file).pipe(res);
  }catch(e){res.writeHead(404);res.end(String(e));}
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
let browser;
try{
  browser=await chromium.launch({executablePath:chrome,headless:true});
  const page=await browser.newPage();page.on('pageerror',e=>console.error(e));
  await page.goto('http://127.0.0.1:'+server.address().port);
  await page.waitForFunction(()=>typeof window.fitActor==='function');
  const {colorMap,mapping,position,index,uv,flipY,...fit}=await page.evaluate(()=>window.fitActor());
  await writeFile(path.join(cache,'skin-base.png'),Buffer.from(colorMap,'base64'));
  await writeFile(path.join(cache,'fitted-mesh.json'),JSON.stringify({mapping,position,index,uv,flipY}));
  execFileSync(python,[path.join(root,'tools/bake_face.py')],{stdio:'inherit'});
  await page.evaluate(()=>window.exportActor());
  await writeFile(path.join(root,'evidence/actor-fit.json'),JSON.stringify(fit,null,2));
  console.log('Fit',fit.initialError,'=>',fit.fitError,'expressions',fit.expressions.length,'bones',fit.bones.length);
}finally{if(browser)await browser.close();server.close();}
