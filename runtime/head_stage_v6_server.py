"""Loopback-only private stage and fixed-origin speech relay. TTS stays running."""
import asyncio
import json
from urllib.parse import urlsplit
from urllib.request import urlopen

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

try:
    from head_study_server import ROOT, variants
    from web_assets import browser_filename, entry_info
except ImportError:
    from runtime.head_study_server import ROOT, variants
    from runtime.web_assets import browser_filename, entry_info

app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
PRIVATE=ROOT/'assets/private/ten24-head'
V9_PACK=ROOT/'assets/v9/web-pack'
WEB_FILES={'head-stage-v6.html','head-stage-v6.css','head-stage-v6.bundle.js',
           'audio-worklet.js','speech-worker.js','neutral.json'}

@app.websocket('/api/perform')
async def relay(client:WebSocket):
    origin=client.headers.get('origin')
    if origin and urlsplit(origin).netloc!=client.headers.get('host'):
        await client.close(code=1008);return
    await client.accept()
    tasks=[]
    try:
        async with connect('ws://127.0.0.1:8764/api/perform',
                           origin='http://127.0.0.1:8764',max_size=8*1024*1024) as upstream:
            async def forward():
                while True:await upstream.send(await client.receive_text())
            async def receive():
                async for message in upstream:await client.send_text(message)
            tasks=[asyncio.create_task(forward()),asyncio.create_task(receive())]
            await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
    except (WebSocketDisconnect,ConnectionClosed):pass
    except OSError:
        await client.send_json({'type':'error','message':'本机语音服务未就绪'})
    finally:
        for task in tasks:task.cancel()
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        try:await client.close()
        except RuntimeError:pass

@app.websocket('/api/bioframe')
async def relay_bioframe(client:WebSocket):
    origin=client.headers.get('origin')
    if origin and urlsplit(origin).netloc!=client.headers.get('host'):
        await client.close(code=1008);return
    await client.accept()
    query=client.url.query
    upstream_url='ws://127.0.0.1:8764/api/bioframe'+(f'?{query}' if query else '')
    tasks=[]
    try:
        async with connect(upstream_url,origin='http://127.0.0.1:8764',max_size=8*1024*1024) as upstream:
            async def forward():
                while True:await upstream.send(await client.receive_text())
            async def receive():
                async for message in upstream:await client.send_text(message)
            tasks=[asyncio.create_task(forward()),asyncio.create_task(receive())]
            await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
    except (WebSocketDisconnect,ConnectionClosed):pass
    except OSError:
        try:await client.send_json({'type':'error','message':'本机 BioFrame 服务未就绪'})
        except RuntimeError:pass
    finally:
        for task in tasks:task.cancel()
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        try:await client.close()
        except RuntimeError:pass

@app.get('/api/meta')
def meta():
    try:
        with urlopen('http://127.0.0.1:8764/api/meta',timeout=15) as response:
            return JSONResponse(json.load(response))
    except OSError as error:raise HTTPException(502,'Local speech metadata unavailable') from error

@app.get('/variants')
def capabilities():
    info=variants(PRIVATE)
    info['hairV6']=(PRIVATE/'runtime/v6/identity-hair.glb').is_file()
    v8=PRIVATE/'runtime/v8'
    info['fittedV8']=all((v8/p).is_file() for p in (
        'identity-fitted-head.glb','identity-fit.json','identity-color.json',
        'identity-hair.glb','eye-audit.json','scan-eyelids-v6.json','face/face-fields.json'
    ))
    v9_meta=V9_PACK/'v9-field-meta.json'
    info['v9SoftTissue']=info['fittedV8'] and v9_meta.is_file() and (V9_PACK/'v9-field-data.bin').is_file()
    if info['v9SoftTissue']:
        try:
            m=json.loads(v9_meta.read_text(encoding='utf-8'))
            info['v9Resolution']=m.get('resolution','local_12k')
            info['v9Tets']=m.get('n_tets',0)
        except (OSError, ValueError, KeyError):
            info['v9Resolution']='local_12k'
    return info

@app.get('/health')
def health():return {'service':'private-animated-head-v6','scope':'local personal research'}

@app.api_route('/{path:path}',methods=['GET','HEAD'])
def file(path:str):
    if not path:target=ROOT/'web/head-stage-v6.html'
    elif path.startswith('web/'):
        name=path[4:]
        if name not in WEB_FILES and name not in entry_info(ROOT/'web','head-stage-v6').get('modules',()):
            raise HTTPException(404)
        target=ROOT/'web'/browser_filename(ROOT/'web',name)
    elif path=='public/detailed-actor.glb':target=ROOT/'assets/detailed-actor.glb'
    elif path.startswith('v9-assets/'):
        target=(V9_PACK/path[10:]).resolve()
        if not target.is_relative_to(V9_PACK.resolve()) or target.suffix.lower() not in {'.json','.bin'}:
            raise HTTPException(404)
    elif path.startswith('assets/'):
        target=(PRIVATE/path[7:]).resolve()
        if not target.is_relative_to(PRIVATE.resolve()) or target.suffix.lower() not in {'.glb','.json','.bin','.jpg','.png'}:
            raise HTTPException(404)
    else:raise HTTPException(404)
    if not target.is_file():raise HTTPException(404)
    return FileResponse(target,headers={'Cache-Control':'no-cache'})

if __name__=='__main__':uvicorn.run(app,host='127.0.0.1',port=8767,log_level='warning')
