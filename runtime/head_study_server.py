"""Serve the local head material study on loopback without changing the TTS app."""
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote,urlsplit
import json
if __package__:
 from .web_assets import browser_filename, entry_info
else:
 from web_assets import browser_filename, entry_info
ROOT=Path(__file__).resolve().parents[1]
def variants(base):
 shared=base/'Textures/JPG'
 maps=('Face/Face_Albedo.jpg','Face/Face_Normal.jpg','Face/Face_Roughness.jpg','Face/Face_Specular.jpg',
       'Eyes/Eyes_Balls_Diffuse.jpg','Eyes/Eyes_Balls_Normals.jpg','Eyes/Eyes_Balls_Roughness.jpg')
 runtime=base/'runtime'
 def present(path):
  try:return path.is_file() and path.stat().st_size>0
  except OSError:return False
 def metadata(name):
  try:
   value=json.loads((runtime/name).read_text(encoding='utf8'))
   return value if isinstance(value,dict) else {}
  except (OSError,ValueError):return {}
 common=all(present(shared/name) for name in maps)
 fit=metadata('identity-fit.json');color=metadata('identity-color.json');hair=metadata('identity-hair.json')
 cam=fit.get('camera') or {}
 camera=isinstance(cam,dict) and all(cam.get(k) for k in ('focalPxAssumed','rotationCanonicalToCameraCV','translationCameraCV_mm'))
 head_hash=fit.get('candidateSHA256')
 fitted=bool(common and camera and head_hash and color.get('candidateSHA256')==head_hash
             and color.get('referenceSHA256')==fit.get('referenceSHA256') and color.get('globalChromaRatio')
             and present(runtime/'identity-fitted-head.glb') and present(runtime/'identity-reference.png'))
 return {'source':common and present(runtime/'source-head.glb'),'fitted':fitted,
         'referenceCamera':bool(camera),'hair':fitted and hair.get('headSHA256')==head_hash and present(runtime/'identity-hair.glb')}

class Handler(SimpleHTTPRequestHandler):
 def translate_path(self,path):
  url=unquote(urlsplit(path).path)
  if url=='/':return str(ROOT/'web/head-study.html')
  if url.startswith('/assets/'):
   base=ROOT/'assets/private/ten24-head';relative=url[len('/assets/'):]
  elif url.startswith('/web/'):
   base=ROOT/'web';relative=url[len('/web/'):]
   allowed={'head-study.html','head-study.css','head-study.bundle.js'}
   if relative not in allowed and relative not in entry_info(base,'head-study').get('modules',()):
    return str(ROOT/'__not_found__')
   relative=browser_filename(base,relative)
  else:return str(ROOT/'__not_found__')
  target=(base/relative).resolve()
  if not target.is_relative_to(base.resolve()) or target.suffix.lower() not in {'.glb','.json','.bin','.jpg','.png','.html','.css','.js'}:return str(ROOT/'__not_found__')
  return str(target)
 def list_directory(self,path):self.send_error(404);return None
 def do_GET(self):
  endpoint=urlsplit(self.path).path
  if endpoint in {'/health','/variants'}:
   value={'service':'private-head-study','scope':'local personal research'} if endpoint=='/health' else variants(ROOT/'assets/private/ten24-head')
   body=json.dumps(value).encode()
   self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
  else:super().do_GET()
if __name__=='__main__':
 ThreadingHTTPServer(('127.0.0.1',8766),Handler).serve_forever()
