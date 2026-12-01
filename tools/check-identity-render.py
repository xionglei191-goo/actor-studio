"""Measure the rendered candidate independently of the fitted vertex controls."""
import hashlib,json
from pathlib import Path
import numpy as np
from landmarks import measure

root=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
folder=root/'evidence/eyelid-v5/head-study'
render=folder/'fitted-reference.png'
actual=measure(render,root/'.cache/face_landmarker.task')
target=json.loads((root/'.cache/portrait-landmarks.json').read_text())
fit=json.loads((root/'assets/private/ten24-head/runtime/identity-fit.json').read_text())
capture=json.loads((folder/'fitted-check.json').read_text())
runtime=root/'assets/private/ten24-head/runtime'
if capture['errors'] or capture['glError'] or capture['contextLost']:raise ValueError('Rendering did not finish cleanly')
for url,record in capture.get('resources',{}).items():
 local=(root/url.lstrip('/')) if url.startswith('/web/') else (root/'assets/private/ten24-head'/url.removeprefix('/assets/'))
 if record['status']!=200 or sha(local)!=record['sha256']:raise ValueError('Captured resource differs from disk: '+url)
for name in ['identity-fitted-head.glb','identity-fit.json','identity-reference.png']:
 if sha(runtime/name)!=capture.get('resources',{}).get('/assets/runtime/'+name,{}).get('sha256'):
  raise ValueError('Rendered asset does not match the current local file: '+name)
if sha(runtime/'identity-fitted-head.glb')!=fit['candidateSHA256']:raise ValueError('Fit report does not match the current candidate')
if sha(root/'.cache/portrait-landmarks.json')!=fit['portraitLandmarksSHA256']:raise ValueError('Target landmarks changed since fitting')
w,h=actual['width'],actual['height'];crop_h=800.;crop_w=crop_h*w/h
camera=json.loads((folder/'fitted-reference-camera.json').read_text())
if (camera['width'],camera['height'])!=(w,h):raise ValueError('Saved camera size does not match the rendered pixels')
cv=fit['camera'];world_to_cv=np.eye(4)
world_to_cv[:3,:3]=cv['rotationCanonicalToCameraCV'];world_to_cv[:3,3]=cv['translationCameraCV_mm']
expected_camera=np.linalg.inv(np.diag([1,-1,-1,1])@world_to_cv)
actual_camera=np.asarray(camera['cameraWorld']).reshape((4,4),order='F')
camera_delta=float(np.max(np.abs(actual_camera-expected_camera)))
if camera_delta>1e-7:raise ValueError(f'Reference camera drifted from fitted pose: {camera_delta}')
if camera.get('settings',{}).get('view')!='reference':raise ValueError('Reference camera view was not captured')
target_pixels=np.asarray(target['landmarks'])[:,:2]*[target['width'],target['height']]
expected=(target_pixels-[768-crop_w/2,360-crop_h/2])*h/crop_h
observed=np.asarray(actual['landmarks'])[:,:2]*[w,h]
groups={'eye_contours':[33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7,362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382],
 'nose':[168,6,197,195,5,4,1,2,94,19,45,220,115,98,97,326,327,344,440,275],
 'mouth':[61,40,37,0,267,270,291,321,314,17,84,91,78,81,82,13,312,311,308,402,317,14,87,178],
 'outline':[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]}
metrics={}
used=set(fit['controlIds'])|set(fit['camera']['poseLandmarks'])
def metric(ids):
 error=np.linalg.norm(observed[ids]-expected[ids],axis=1)*crop_h/h
 return {'count':len(ids),'rmsOriginalPhotoPx':float(np.sqrt(np.mean(error**2))),'maxOriginalPhotoPx':float(error.max()),'meanOffsetOriginalPhotoPx':((observed[ids]-expected[ids]).mean(0)*crop_h/h).tolist()}
for name,ids in groups.items():
 metrics[name]={'all':metric(ids),'withheldFromShapeAndCamera':metric([i for i in ids if i not in used])}
report={'render':str(render.relative_to(root)),'renderSHA256':hashlib.sha256(render.read_bytes()).hexdigest(),
 'candidateSHA256':fit['candidateSHA256'],'cameraMatrixMaximumDifference':camera_delta,'metrics':metrics,
 'cameraSHA256':sha(folder/'fitted-reference-camera.json'),'captureSHA256':sha(folder/'fitted-check.json'),
 'targetLandmarksSHA256':sha(root/'.cache/portrait-landmarks.json'),'landmarkerSHA256':sha(root/'.cache/face_landmarker.task'),
 'method':'Detect landmarks anew on the finished Three.js rendering. Compare with original portrait coordinates under the matched fitted camera. This includes shading and detection uncertainty, unlike vertex reprojection.',
 'limitations':'Single image face detector. This is a frontal resemblance diagnostic, not proof of identity or 3D depth accuracy.'}
(folder/'render-identity-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(folder/'render-identity-points.json').write_text(json.dumps({'expected':expected.tolist(),'observed':observed.tolist()}),encoding='utf-8')
print(json.dumps(report,indent=2))
