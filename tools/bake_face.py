"""Transfer the observed skin to the fitted mesh UVs, keeping unseen skin and eye sockets separate."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator


ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/".cache"
OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
EYES=[[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246],
      [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]]


def bake():
    geo=json.loads((CACHE/"fitted-mesh.json").read_text())
    measured=json.loads((CACHE/"portrait-landmarks.json").read_text())
    photo=cv2.imread(str(ROOT/"reference/model.png"))
    base=cv2.imread(str(CACHE/"skin-base.png"))
    face=np.array(geo["mapping"])
    dots=np.array(measured["landmarks"])[:468,:2]*[measured["width"],measured["height"]]
    # Preserve the 3D shape while correcting local registration against the photographed landmarks.
    design=np.column_stack([face,np.ones(len(face))])
    projection=np.linalg.lstsq(design,dots,rcond=None)[0]
    frame=design@projection
    pos=np.array(geo["position"]).reshape(-1,3)
    pixels=np.column_stack([pos,np.ones(len(pos))])@projection
    if (CACHE/"neutral-face.png").exists() and (CACHE/"calibration.json").exists():
        from landmarks import measure
        neutral=measure(CACHE/"neutral-face.png", CACHE/"face_landmarker.task")
        frame=np.array(neutral["landmarks"])[:468,:2]*[neutral["width"],neutral["height"]]
        projection=np.array(json.loads((CACHE/"calibration.json").read_text()))
        pixels=np.column_stack([pos,np.ones(len(pos))])@projection
    warp=LinearNDInterpolator(frame,dots-frame,fill_value=0)
    pixels+=warp(pixels)
    mask=np.zeros(photo.shape[:2],np.uint8)
    cv2.fillPoly(mask,[np.rint(dots[OVAL]).astype(np.int32)],255)
    for ring in EYES:
        cv2.fillPoly(mask,[np.rint(dots[ring]).astype(np.int32)],0)
    inner=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    alpha=np.clip(inner/(0.085*np.ptp(dots[:,0])),0,1).astype('f')
    uv=np.array(geo["uv"]).reshape(-1,2)
    # Three's default flipY uploads a flipped image, so v=0 corresponds to its bottom.
    if geo["flipY"]: uv[:,1]=1-uv[:,1]
    uv*=np.array([base.shape[1]-1,base.shape[0]-1])
    original=base.copy()
    written=np.zeros(base.shape[:2],np.uint8)
    lower=face[:,1].min()-.015
    for tri in np.array(geo["index"]).reshape(-1,3):
        pts=pos[tri]
        if pts[:,1].min()<lower:
            # Fit the white inner blouse to the body inside the jacket opening.
            cx,cy,cz=pts.mean(axis=0)
            if cz>.035 and 1.00<cy<1.16+min(.115,abs(cx)*1.85):
                ut=np.rint(uv[tri]).astype("i")
                shade=int(230+7*np.cos(80*cx+12*cy))
                cv2.fillConvexPoly(base,ut,(shade-5,shade-2,shade))
            continue
        n=np.cross(pts[1]-pts[0],pts[2]-pts[0])
        norm=np.linalg.norm(n)
        if norm<1e-12 or n[2]/norm<.16: continue
        uvtri=uv[tri].astype('f'); src=pixels[tri].astype('f')
        x,y,w,h=cv2.boundingRect(uvtri)
        if x<0 or y<0 or w<1 or h<1 or x+w>base.shape[1] or y+h>base.shape[0]: continue
        u=uvtri-[x,y]
        matrix=cv2.getAffineTransform(u.astype('f'),src)
        flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP
        part=cv2.warpAffine(photo,matrix,(w,h),flags=flags)
        weights=cv2.warpAffine(alpha,matrix,(w,h),flags=flags)
        tri_mask=np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(tri_mask,np.rint(u).astype('i'),255)
        weights*=tri_mask/255.*np.clip((n[2]/norm-.16)/.38,0,1)
        weighted=weights[:,:,None]
        region=base[y:y+h,x:x+w]; base_region=original[y:y+h,x:x+w]
        blend=(base_region*(1-weighted)+part*weighted).astype(np.uint8)
        np.copyto(region,blend,where=(weighted>0))
        written[y:y+h,x:x+w] |= (weights>.35).astype(np.uint8)
    if written.sum()<1000: raise ValueError("Insufficient visible UV coverage")
    cv2.imwrite(str(CACHE/"skin-fitted.png"),base)
    print(f"Photo mapped onto {int(written.sum())} visible skin texels")


if __name__=="__main__":
    bake()
