"""Fetch verified mouth maps from the already documented original ZIP."""
import hashlib,json,struct,zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
root=Path(__file__).resolve().parents[1];base=root/'assets/private/ten24-head'
index=json.loads((base/'archive-index.json').read_text());url=index['source'];etag=index['sourceETag']
names=['Teeth_diffuse.jpg','Teeth_Normal.jpg','Teeth_occlusion.jpg','Teeth_Roughness.jpg','Tongue_Diffuse.jpg','Tongue_Normal.jpg','Tongue_Roughness.jpg']
entries=[e for e in index['entries'] if e['member'] in {'Textures/JPG/Mouth/'+n for n in names}]
if len(entries)!=len(names):raise ValueError('Missing original mouth maps in ZIP index')
def part(start,size):
 req=Request(url,headers={'Range':f'bytes={start}-{start+size-1}','If-Match':etag})
 with urlopen(req,timeout=90) as response:
  if response.status!=206 or response.headers.get('ETag')!=etag:raise ValueError('Unexpected archive version or ignored range')
  data=response.read()
 if len(data)!=size:raise ValueError('Incomplete range')
 return data
def extract(e):
 dest=(base/e['member']).resolve()
 if not dest.is_relative_to(base.resolve()):raise ValueError('ZIP member escaped asset directory')
 if dest.exists():data=dest.read_bytes()
 else:
  header=part(e['localHeaderOffset'],30)
  if header[:4]!=b'PK\x03\x04':raise ValueError('ZIP local header mismatch')
  n,x=struct.unpack_from('<HH',header,26)
  compressed=part(e['localHeaderOffset']+30+n+x,e['compressedBytes'])
  data=zlib.decompress(compressed,-15) if e['compressionMethod']==8 else compressed
 if len(data)!=e['bytes'] or f'{zlib.crc32(data)&0xffffffff:08x}'!=e['zipCRC32']:raise ValueError('Original mouth map checksum mismatch')
 dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():dest.write_bytes(data)
 return {**e,'sha256':hashlib.sha256(data).hexdigest()}
with ThreadPoolExecutor(max_workers=3) as pool:files=list(pool.map(extract,entries))
out=base/'runtime/v6/mouth-textures.json'
out.write_text(json.dumps({'source':url,'sourceETag':etag,'license':'../../legal/official-license.txt','scope':'Local personal research, original mouth PBR maps','files':files},indent=2),encoding='utf-8')
print(json.dumps({'files':len(files),'bytes':sum(f['bytes'] for f in files),'manifest':str(out)}))
