"""Estimate one chromatic balance from paired front-skin samples, not lighting."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_detailed_actor import Gltf
root=Path(__file__).resolve().parents[1];folder=root/'assets/private/ten24-head';runtime=folder/'runtime'
path=runtime/'identity-fitted-head.glb';g=Gltf(path)
head=next(m for m in g.doc['meshes'] if m['name']=='Head')['primitives'][0]['attributes']
uv0=g.array(head['TEXCOORD_0']);uv1=g.array(head['TEXCOORD_1']);weight=g.array(head['_PORTRAIT_WEIGHT']).ravel()
def sample(file,uv):
 image=np.asarray(Image.open(file).convert('RGB'));h,w=image.shape[:2]
 q=np.minimum(np.maximum(uv,0),1)
 return image[np.minimum((q[:,1]*h).astype(int),h-1),np.minimum((q[:,0]*w).astype(int),w-1)].astype(float)/255
source=sample(folder/'Textures/JPG/Face/Face_Albedo.jpg',uv0)
target=sample(root/'reference/model.png',uv1)
valid=(weight>.85)&(target[:,0]/np.maximum(target[:,1],.01)<1.45)&(source[:,0]/np.maximum(source[:,1],.01)<1.7)&(target.min(axis=1)>.2)
def chroma(c):
 c=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
 return c/np.maximum(c@np.array([.2126,.7152,.0722]),.01)[:,None]
sourceMean=np.median(chroma(source[valid]),axis=0);targetMean=np.median(chroma(target[valid]),axis=0)
ratio=targetMean/sourceMean
report={'samples':int(valid.sum()),'sourceChroma':sourceMean.tolist(),'referenceChroma':targetMean.tolist(),'globalChromaRatio':ratio.tolist(),
 'candidateSHA256':hashlib.sha256(path.read_bytes()).hexdigest(),'referenceSHA256':hashlib.sha256((root/'reference/model.png').read_bytes()).hexdigest(),
 'limits':'Reference is one lit portrait. Only chromatic balance is estimated; no claim of recovered spectral albedo, scene illumination, or measured hidden skin.'}
(runtime/'identity-color.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
