"""Build a continuous, masked differential field without reducing raw U16 to U8."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,distance_transform_edt
root=Path(__file__).resolve().parents[1]
source=root/'assets/ocular/v4-research/lee-perry-smith'
output=root/'assets/detail/ocular/v4/lps-periocular';output.mkdir(parents=True,exist_ok=True)
regions=json.loads((source/'regions.json').read_text('utf-8'))
region=regions['region'];width,height=region['width'],region['height']
x0,y0,x1,y1=region['sourceRect6000']
with Image.open(source/'bump.png') as atlas:
    raw=np.asarray(atlas)[y0:y1,x0:x1].astype('<f4')/np.float32(65535)
mask=(source/region['validUint8']).read_bytes()
if (raw.shape!=(height,width) or hashlib.sha256(raw.tobytes()).hexdigest()!=region['height_sha256']
        or hashlib.sha256(mask).hexdigest()!=region['mask_sha256']):
    raise ValueError("Unexpected height or coverage data")
valid=np.frombuffer(mask,dtype='u1').reshape(height,width)>0
# Remove low frequency donor anatomy. The live mesh provides its own folds.
relief=gaussian_filter(raw,.8)-gaussian_filter(raw,6.)
dy,dx=np.gradient(relief)
fade=np.clip(distance_transform_edt(valid)/12.,0,1);fade=fade*fade*(3-2*fade)
data=np.stack([dx,dy,fade,np.zeros_like(dx)],axis=-1).astype('<f4')
target=output/'gradient-f32le.bin';data.tofile(target)
for name in ['License.txt','Infinite-Scan_License.txt']:
 shutil.copyfile(source/name,output/name)
meta={
 'source':regions['source'],'sourceZIP':regions['sourceZIP'],'license':regions['license'],'licenseURL':regions['licenseURL'],
 'width':width,'height':height,'sourceUV':region['sourceUV'],'file':target.name,
 'format':'RGBA Float32LE. R/G: normalized original height derivative per original crop pixel; B: eroded valid skin coverage; A: zero. Image top-to-bottom. No color transfer.',
 'filters':{'fineGaussianSigmaPixels':.8,'broadGaussianSigmaPixels':6.,'maskFadePixels':12},
 'rawHeightSha256':region['height_sha256'],
 'gradientSha256':hashlib.sha256(target.read_bytes()).hexdigest(),
 'attribution':'Lee Perry-Smith / Infinite-Realities, CC BY 3.0. Atlas conversions Morgan McGuire and Guedis Cardenas. Region masks and differential field are derivatives.',
 'limits':['No target-person scan or calibrated metric height.','Masked aperture and red spots are excluded; no claim of measured closed-lid centre.','Source bands are registered to target skin coordinates; source identity and broad shape are not copied.']
}
(output/'source.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print(json.dumps({'width':width,'height':height,'bytes':target.stat().st_size,'maskedFraction':float(np.mean(fade==0))}))
