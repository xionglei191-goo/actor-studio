"""Fit a low-frequency frontal identity candidate to the private Ten24 scan on CPU.

The source render and its Three.js camera come from the same registered source
GLB. The supplied portrait's depth, focal length and neutral expression are not
known. Optimize a camera first, then a smooth in-plane tissue deformation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from build_detailed_actor import Gltf, DTYPES, TYPES
from landmarks import measure


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "assets/private/ten24-head/runtime"
MODEL_TASK = ROOT / ".cache/face_landmarker.task"
EYES = [[33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],
        [362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382]]
FEATURES = {
    "eyes": EYES[0]+EYES[1],
    "brows": [70,63,105,66,107,55,65,52,53,46,336,296,334,293,300,276,283,282,295,285],
    "nose": [168,6,197,195,5,4,1,2,94,19,45,220,115,98,97,326,327,344,440,275],
    "mouth": [61,40,37,0,267,270,291,321,314,17,84,91,78,81,82,13,312,311,308,402,317,14,87,178],
    "oval": [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
             152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109],
    "cheeks": [116,123,50,101,205,187,117,118,119,120,100,329,349,348,347,346,345,411,425,330,280,352],
}
# Fixed subsets are withheld from the shape solve; source/target share semantic indices.
FIT_IDS = {
    "eyes": [33,160,159,157,133,154,145,163,362,385,386,388,263,390,374,381],
    "brows": [70,105,107,55,46,336,334,300,276,285],
    "nose": [168,197,5,1,2,45,98,97,326,327,275],
    "mouth": [61,40,37,0,267,270,291,314,17,84,13,14],
    "oval": [10,297,284,356,454,361,397,379,400,152,176,150,172,132,234,127,54,67],
    "cheeks": [116,50,101,187,119,347,411,330,280,345],
}
POSE_IDS = [33,133,362,263,168,6,197,1,98,327,116,345,101,330,50,280]
WEIGHTS = {"eyes":1.0,"brows":.52,"nose":.76,"mouth":.76,"oval":.62,"cheeks":.42}


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def unit(values):
    return values / np.maximum(np.linalg.norm(values,axis=-1,keepdims=True),1e-12)


def matrix(raw):
    a=np.array(raw,dtype=float)
    return a.reshape(4,4,order="F") if a.ndim==1 else a


def transform(points, mat):
    return points@mat[:3,:3].T+mat[:3,3]


def rigid_rotation(a):
    u,_,vt=np.linalg.svd(a)
    u[:,-1]*=np.linalg.det(u@vt)
    return u@vt


def nodes_world(doc):
    nodes=doc["nodes"]; result={}
    def visit(i, parent):
        n=nodes[i]
        if "matrix" in n:
            local=matrix(n["matrix"])
        else:
            local=np.eye(4)
            local[:3,:3]=Rotation.from_quat(n.get("rotation",[0,0,0,1])).as_matrix()@np.diag(n.get("scale",[1,1,1]))
            local[:3,3]=n.get("translation",[0,0,0])
        world=parent@local
        if "mesh" in n: result[n["name"]]=(world,doc["meshes"][n["mesh"]]["primitives"])
        for child in n.get("children",[]):visit(child,world)
    for i in doc["scenes"][doc.get("scene",0)]["nodes"]:visit(i,np.eye(4))
    return result


def write_attr(glb, index, values, limits=False):
    a=glb.doc["accessors"][index];view=glb.doc["bufferViews"][a["bufferView"]]
    dt=np.dtype(DTYPES[a["componentType"]]); w=TYPES[a["type"]]
    target=np.ndarray((a["count"],w),dtype=dt,buffer=glb.data,
        offset=view.get("byteOffset",0)+a.get("byteOffset",0),
        strides=(view.get("byteStride",w*dt.itemsize),dt.itemsize))
    target[:]=values
    if limits:
        a["min"]=target.min(0).tolist();a["max"]=target.max(0).tolist()


def cam_value(cam,*keys):
    for key in keys:
        if key in cam:return cam[key]
    raise KeyError(f"Camera capture requires {keys}")


def source_projection(cam,size):
    w,h=size
    projection=matrix(cam_value(cam,"projectionMatrix","projection"))
    camera_world=matrix(cam_value(cam,"cameraWorld","matrixWorld","cameraMatrixWorld","world"))
    model_world=matrix(cam.get("modelWorld",cam.get("modelMatrixWorld",np.eye(4))))
    model_view=np.linalg.inv(camera_world)@model_world
    clip=projection@model_view
    def project(x):
        c=x@clip[:3,:3].T+clip[:3,3]
        divisor=x@clip[3,:3]+clip[3,3]
        ndc=c[:,:2]/divisor[:,None]
        return np.c_[(ndc[:,0]+1)*w*.5,(1.-ndc[:,1])*h*.5], divisor
    return project,model_view


class VisibleSurface:
    """Pick frontmost perspective-correct intersections in the source render."""
    def __init__(self,verts,faces,project):
        self.verts=verts;self.faces=faces
        pix,self.divisor=project(verts)
        self.tris=pix[faces]
        self.lo=self.tris.min(1);self.hi=self.tris.max(1)
        self.nearest=cKDTree(self.tris.mean(1))

    def point(self,q,max_miss):
        ids=np.flatnonzero(np.all((self.lo<=q)&(self.hi>=q),axis=1))
        if len(ids):
            a,b,c=np.moveaxis(self.tris[ids],1,0)
            ab=b-a;ac=c-a;ap=q-a
            denom=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
            valid=abs(denom)>1e-8
            denom=np.where(valid,denom,1.)
            u=(ap[:,0]*ac[:,1]-ap[:,1]*ac[:,0])/denom
            v=(ab[:,0]*ap[:,1]-ab[:,1]*ap[:,0])/denom
            keep=valid&(u>=-1e-5)&(v>=-1e-5)&(u+v<=1.00001)
            if keep.any():
                tri=self.faces[ids[keep]]
                weights=np.column_stack([1-u[keep]-v[keep],u[keep],v[keep]])/self.divisor[tri]
                depth=1/weights.sum(1)
                k=np.argmin(np.where(depth>0,depth,np.inf))
                return (weights[k]*depth[k])@self.verts[tri[k]],0.
        # A silhouette landmark can land on an antialiased pixel outside the
        # front surface. Use the closest projected triangle edge within tolerance.
        _,ids=self.nearest.query(q,k=min(80,len(self.faces)))
        ids=np.atleast_1d(ids)
        tris=self.tris[ids]
        a=tris[:,[0,1,2]]; b=tris[:,[1,2,0]];ab=b-a
        t=np.clip(np.sum((q-a)*ab,axis=2)/np.maximum(np.sum(ab*ab,axis=2),1e-8),0,1)
        d=np.linalg.norm(a+t[...,None]*ab-q,axis=2)
        miss=float(d.min())
        if miss>max_miss:return None,miss
        close=d<=miss+.25
        inds=self.faces[ids];i0=inds[:,[0,1,2]];i1=inds[:,[1,2,0]]
        wa=(1-t)/self.divisor[i0];wb=t/self.divisor[i1]
        z=1/(wa+wb)
        k,j=np.unravel_index(np.argmin(np.where(close&(z>0),z,np.inf)),z.shape)
        return (wa[k,j]*self.verts[i0[k,j]]+wb[k,j]*self.verts[i1[k,j]])*z[k,j],miss


def fit_camera(points, q, ids, target, source, model_view, size):
    w,h=size; center=np.array([w/2,h/2]); focal=1.65*max(w,h)
    gl_to_cv=np.diag([1.,-1.,-1.])
    rt=rigid_rotation(np.array(target["faceMatrix"])[:3,:3])
    rs=rigid_rotation(np.array(source["faceMatrix"])[:3,:3])
    base=gl_to_cv@rt@rs.T@rigid_rotation(model_view[:3,:3])
    a=points[ids];y=q[ids]
    width=np.linalg.norm(q[33]-q[263]);span=np.linalg.norm((base@(points[33]-points[263]))[:2])
    distance=focal*span/width-np.mean((a@base.T)[:,2])
    approx=np.mean((y-center)*(distance+(a@base.T)[:,2,None])/focal-(a@base.T)[:,:2],axis=0)
    def params(theta):
        r=Rotation.from_rotvec(theta[:3]).as_matrix()@base
        return r,np.r_[theta[3:5],distance*np.exp(theta[5])]
    def project(x,r,t):
        cv=x@r.T+t
        return center+focal*cv[:,:2]/cv[:,2,None]
    def loss(theta):
        r,t=params(theta)
        return np.r_[(project(a,r,t)-y).ravel(),theta[:3]*np.array([110,110,155]),theta[5]*5.]
    bound=np.radians([6.,6.,5.])
    fit=least_squares(loss,np.r_[0.,0.,0.,approx,0.],bounds=(np.r_[-bound,-np.inf,-np.inf,-.28],np.r_[bound,np.inf,np.inf,.28]),
        loss="soft_l1",f_scale=2.5,x_scale="jac",max_nfev=180)
    r,t=params(fit.x)
    def projection(p):return project(p,r,t)
    def at_z(screen,z):
        cam=-r.T@t
        rays=np.column_stack(((screen-center)/focal,np.ones(len(screen))))@r
        return cam+rays*((z-cam[2])/rays[:,2])[:,None]
    return projection,at_z,{"focalPxAssumed":focal,"principalPointPx":center.tolist(),
        "rotationCanonicalToCameraCV":r.tolist(),"translationCameraCV_mm":t.tolist(),
        "headRotationAdjustmentDegFromMediaPipePrior":np.degrees(fit.x[:3]).tolist(),"poseLandmarks":ids.tolist()}


def ramp(low,high,x):
    t=np.clip((x-low)/(high-low),0.,1.)
    return t*t*(3-2*t),np.where((t>0)&(t<1),6*t*(1-t)/(high-low),0.)


class FaceField:
    def __init__(self, anchors, delta, weight):
        coarse=np.asarray([(x,y) for x in [-72,-48,-24,0,24,48,72] for y in [-93,-66,-40,-15,10,36,62]],float)
        fine=np.array([(x,y) for x in [-46,-32,-18,0,18,32,46] for y in [-63,-52,-38,-19,0,15]])
        self.centers=np.vstack((coarse,fine))
        self.sigma=np.r_[np.full(len(coarse),34.),np.full(len(fine),12.)]
        self.gain=1.
        design=self.basis(anchors[:,:2])*self.gate(anchors)[0][:,None]
        penalty=np.r_[np.full(len(coarse),.135),np.full(len(fine),.54)]
        robust=np.ones(len(weight))
        for _ in range(4):
            w=np.sqrt(weight*robust)
            self.coef=np.linalg.lstsq(np.vstack([design*w[:,None],np.diag(penalty)]),
                np.vstack([delta*w[:,None],np.zeros((len(penalty),2))]),rcond=1e-8)[0]
            e=np.linalg.norm(design@self.coef-delta,axis=1)
            robust=np.minimum(1.,3./np.maximum(e,1e-8))

    def basis(self,xy):
        return np.exp(-.5*cdist(xy,self.centers,"sqeuclidean")/(self.sigma**2))

    @staticmethod
    def gate(p):
        a,da=ramp(-161,-111,p[:,1]);b,db=ramp(62,100,p[:,1]);c,dc=ramp(-87,-22,p[:,2])
        weight=a*(1-b)*c
        return weight,(da*(1-b)-a*db)*c,a*(1-b)*dc

    def apply(self,p, normals=None, check=False):
        out=p.copy();out_n=np.empty_like(normals) if normals is not None else None
        max_stretch=0.;min_stretch=np.inf
        inv_sigma2=1/self.sigma**2
        dx_coeff=self.coef*inv_sigma2[:,None]
        for start in range(0,len(p),4096):
            stop=min(start+4096,len(p));x=p[start:stop]
            b=self.basis(x[:,:2]);f=b@self.coef
            g,gy,gz=self.gate(x)
            out[start:stop,:2]+=self.gain*g[:,None]*f
            if normals is None and not check: continue
            coef_sum=b@dx_coeff
            fx=b@(dx_coeff*self.centers[:,0,None])-x[:,0,None]*coef_sum
            fy=b@(dx_coeff*self.centers[:,1,None])-x[:,1,None]*coef_sum
            x_der=self.gain*g[:,None]*fx
            y_der=self.gain*(g[:,None]*fy+gy[:,None]*f)
            z_der=self.gain*gz[:,None]*f
            a=1+x_der[:,0];c=x_der[:,1];bxy=y_der[:,0];d=1+y_der[:,1];det=a*d-bxy*c
            if check:
                if np.min(det)<=0:return out,out_n,0.,np.inf
                trace=a*a+bxy*bxy+c*c+d*d
                disc=np.sqrt(np.maximum(0,trace*trace-4*det*det))
                min_stretch=min(min_stretch,float(np.sqrt(np.maximum((trace-disc)*.5,0)).min()))
                max_stretch=max(max_stretch,float(np.sqrt((trace+disc)*.5).max()))
            if normals is not None:
                n=normals[start:stop]
                nx=(d*n[:,0]-c*n[:,1])/det
                ny=(-bxy*n[:,0]+a*n[:,1])/det
                nz=n[:,2]-z_der[:,0]*nx-z_der[:,1]*ny
                out_n[start:stop]=unit(np.column_stack([nx,ny,nz]))
        return out,out_n,min_stretch,max_stretch


def points(record):
    return np.asarray(record["landmarks"])[:,:2]*[record["width"],record["height"]]


def make_surface(glb,nodes,name,project):
    m,prims=nodes[name];verts=[];faces=[];offset=0
    for pr in prims:
        v=transform(glb.array(pr["attributes"]["POSITION"]),m)
        faces.append(glb.array(pr["indices"]).reshape(-1,3)+offset);verts.append(v);offset+=len(v)
    return VisibleSurface(np.vstack(verts),np.vstack(faces),project)


def snap_visible_lids(src, miss, source_xy, skin, lenses, project):
    """Some synthetic-image detections fall inside the eyelid opening.

    Select the nearest skin outward from the detected rim for which the
    corneal/ocular shell no longer occludes the head. Never use a socket-wall
    point as supervision for the upper external eyelid.
    """
    report={}
    def blockage(pixel,point,lens):
        contact,error=lens.point(pixel,0.)
        if contact is None or error>.01:return 0.
        return float((project(point[None])[1]-project(contact[None])[1])[0])
    for ring,side,iris in zip(EYES,["Right","Left"],[468,473]):
        lens=lenses[side]
        for j,i in enumerate(ring):
            if not np.isfinite(src[i,0]):continue
            q=source_xy[i]
            hidden=blockage(q,src[i],lens)
            if hidden<=.6:continue
            tan=unit((source_xy[ring[(j+1)%len(ring)]]-source_xy[ring[j-1]])[None])[0]
            normal=np.array([-tan[1],tan[0]])
            if normal@(q-source_xy[iris])<0:normal*=-1
            replacement=None
            for distance in np.arange(.5,12.1,.5):
                for slide in (0.,-.45,.45):
                    pixel=q+normal*distance+tan*slide
                    found,err=skin.point(pixel,0.)
                    if found is None or err>.01:continue
                    remaining=blockage(pixel,found,lens)
                    if remaining<=.6:
                        replacement=(found,pixel,float(np.linalg.norm(pixel-q)),remaining)
                        break
                if replacement is not None:break
            if replacement is None:
                src[i]=np.nan;miss[i]=np.inf
                report[str(i)]={"discarded":True,"originalOcclusionMm":hidden}
                continue
            src[i],pixel,shift,remaining=replacement
            report[str(i)]={"side":side,"detectedPx":q.tolist(),"visibleRimPx":pixel.tolist(),
                "sourcePixelShift":shift,"originalOcclusionMm":hidden,"remainingOcclusionMm":max(remaining,0.)}
    return report


def summarize(values):
    if not len(values):return None
    return {"N":len(values),"median":float(np.median(values)),"rms":float(np.sqrt(np.mean(values**2))),"p90":float(np.percentile(values,90))}


def portrait_texture(target, source_points, face_vertices, target_project, camera):
    """Attach photo coordinates only to visible frontal tissue.

    GLTF UVs use image top-left. The weight uses a soft photo-space skin mask,
    a head depth buffer in the fitted photo camera, and surface-space tapers.
    """
    w,h=int(target["width"]),int(target["height"])
    q=points(target)
    mask=np.zeros((h,w),dtype=np.uint8)
    def polygon(indices):
        return np.rint(q[indices]).astype(np.int32)
    cv2.fillPoly(mask,[polygon(FEATURES["oval"])],255)
    obstacles=np.zeros_like(mask)
    eyebrows=[FEATURES["brows"][:10],FEATURES["brows"][10:]]
    for region in EYES+eyebrows:
        cv2.fillPoly(obstacles,[polygon(region)],255)
    eye_span=np.linalg.norm(q[33]-q[263])
    pad=max(2,int(round(.012*eye_span)))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,2*pad+1))
    obstacles=cv2.dilate(obstacles,kernel)
    # The vermilion can carry its own regional pigment, but the mouth aperture
    # may contain teeth, deep shadow or background from the reference pose.
    inner_lips=[78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]
    cv2.fillPoly(obstacles,[polygon(inner_lips)],255)
    cv2.polylines(obstacles,[polygon(inner_lips)],True,255,2)
    mask[obstacles>0]=0
    distance=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    weight_image=ramp(1.5,max(7.,.042*eye_span),distance)[0]
    r=np.asarray(camera["rotationCanonicalToCameraCV"]);t=np.asarray(camera["translationCameraCV_mm"])
    camera_center=-r.T@t
    screen=target_project(face_vertices)
    z=face_vertices@r[2]+t[2]
    front=np.full((h,w),np.inf,dtype=np.float32)
    base=np.floor(screen).astype(np.int32)
    for ax,ay in ((0,0),(1,0),(0,1),(1,1)):
        x=base[:,0]+ax;y=base[:,1]+ay
        on=(x>=0)&(x<w)&(y>=0)&(y<h)&(z>0)
        np.minimum.at(front,(y[on],x[on]),z[on])
    chin=source_points[152,1];temples=source_points[[234,454],0];xmid=temples.mean();half=np.ptp(temples)*.5
    def channels(x,normal):
        pix=target_project(x)
        uv=pix/np.array([w,h])
        inside=np.all((uv>=0)&(uv<=1),axis=1)
        ij=np.clip(np.rint(pix).astype(np.int32),[0,0],[w-1,h-1]);col,row=ij.T
        delta=(x@r[2]+t[2])-front[row,col]
        visible=1.-ramp(1.3,4.6,np.maximum(delta,0))[0]
        facing=ramp(.10,.60,np.sum(normal*unit(camera_center-x),axis=1))[0]
        depth=ramp(-78.,-25.,x[:,2])[0]
        neck=ramp(chin-5.,chin+4.,x[:,1])[0]
        lateral=1.-ramp(half-4.,half+4.,np.abs(x[:,0]-xmid))[0]
        weight=weight_image[row,col]*inside*visible*facing*depth*neck*lateral
        return uv.clip(0.,1.), weight.astype(np.float32)
    return channels,weight_image,{"chinYmm":float(chin),"temporalXMidMm":float(xmid),"temporalHalfWidthMm":float(half),
        "flippedTextureY":False,"eyeAndBrowDilatePx":pad,"occlusionDepthTaperMm":[1.3,4.6]}


def main():
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument("--source-render",required=True,type=Path)
    opt.add_argument("--source-camera",required=True,type=Path)
    opt.add_argument("--source-glb",type=Path,default=PRIVATE/"source-head.glb")
    opt.add_argument("--reference",type=Path,default=ROOT/"reference/model.png")
    opt.add_argument("--target-landmarks",type=Path,default=ROOT/".cache/portrait-landmarks.json")
    opt.add_argument("--out",type=Path,default=PRIVATE)
    args=opt.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    output=args.out/"identity-fitted-head.glb"
    if output.resolve()==args.source_glb.resolve():raise ValueError("Choose a separate candidate output")
    cam=json.loads(args.source_camera.read_text(encoding="utf-8-sig"))
    target=json.loads(args.target_landmarks.read_text(encoding="utf-8-sig"))
    source=measure(args.source_render,MODEL_TASK)
    source_xy=points(source);target_xy=points(target)
    if len(source_xy)<478 or len(target_xy)<478:raise ValueError("The 478-point model is required")
    size=(source["width"],source["height"])
    if "width" in cam and "height" in cam and tuple(map(int,(cam["width"],cam["height"])))!=size:
        raise ValueError(f"Source camera viewport does not match the landmark image {size}")
    project,model_view=source_projection(cam,size)
    g=Gltf(args.source_glb);nodes=nodes_world(g.doc)
    surface=make_surface(g,nodes,"Head",project)
    src=np.full((len(source_xy),3),np.nan);miss=np.full(len(src),np.inf)
    ids_all=sorted(set(POSE_IDS).union(*FEATURES.values()))
    tolerance=max(3.,.026*np.linalg.norm(source_xy[33]-source_xy[263]))
    for i in ids_all:
        hit,err=surface.point(source_xy[i],tolerance)
        if hit is not None:src[i]=hit;miss[i]=err
    left_eye=make_surface(g,nodes,"Realtime Eyeball Left",project)
    right_eye=make_surface(g,nodes,"Realtime Eyeball Right",project)
    lens_surfaces={side:make_surface(g,nodes,"Lens "+side,project) for side in ("Left","Right")}
    corrected=snap_visible_lids(src,miss,source_xy,surface,lens_surfaces,project)
    valid=np.isfinite(src[:,0])
    # Iris centers can fall behind a corneal highlight. The visibility tests
    # here are diagnostics and do not constrain identity or eyeball shape.
    iris_side={}
    for i in [468,473]:
        hits=[(side,s.point(source_xy[i],tolerance)) for side,s in [("Left",left_eye),("Right",right_eye)]]
        side,best=min(hits,key=lambda a:a[1][1])
        if best[0] is not None:src[i]=best[0];miss[i]=best[1];iris_side[i]=side
    pose_ids=np.array([i for i in POSE_IDS if valid[i]])
    if len(pose_ids)<10:raise ValueError("Not enough front-surface camera anchors")
    target_project,at_z,camera=fit_camera(src,target_xy,pose_ids,target,source,model_view,(target["width"],target["height"]))
    control=[];weight=[];clamped=[]
    for feature,indices in FIT_IDS.items():
        for i in indices:
            if not valid[i]:continue
            control.append(i)
            correction=corrected.get(str(i),{}).get("sourcePixelShift",0.)
            weight.append(WEIGHTS[feature]/(1+miss[i]+.15*correction))
    control=np.array(control);weight=np.array(weight)
    observed=at_z(target_xy[control],src[control,2])-src[control]
    delta=observed[:,:2].copy()
    # A single talking or smiling photograph observes only a partially
    # expression-specific mouth/eyebrow shape. Regularize vertical change.
    for j,i in enumerate(control):
        if i in FIT_IDS["mouth"]:delta[j,1]*=.72
        if i in FIT_IDS["brows"]:delta[j,1]*=.75
        mag=np.linalg.norm(delta[j])
        if mag>12:
            clamped.append(int(i));delta[j]*=12/mag
    if len(control)<45:raise ValueError("Too few valid source correspondences")
    field=FaceField(src[control],delta,weight)
    bounds_sample=surface.verts[::7]
    for _ in range(20):
        out,_,low,high=field.apply(bounds_sample,check=True)
        maxmove=float(np.linalg.norm(out-bounds_sample,axis=1).max())
        if low>=.70 and high<=1.38 and maxmove<=12:break
        field.gain*=.9
    else:raise ValueError("Unable to bound low-frequency surface strain")
    eye_moves={}
    for side,s in [("Left",left_eye),("Right",right_eye)]:
        center=(s.verts.min(0)+s.verts.max(0))*.5
        shifted,_,_,_=field.apply(center[None,:]);eye_moves[side]=(center,shifted[0]-center)
    oral_anchor=(src[61]+src[291])*.5 if valid[61] and valid[291] else np.array([0.,-53.,0.])
    oral_new,_,_,_=field.apply(oral_anchor[None,:]);oral_shift=oral_new[0]-oral_anchor
    head_fit=field.apply(surface.verts)[0]
    registered=src.copy()
    registered[valid]=field.apply(src[valid])[0]
    skin_uv,mask_uv,uv_info=portrait_texture(target,registered,head_fit,target_project,camera)
    Image.fromarray(np.uint8(np.round(mask_uv*255))).save(args.out/"identity-projection-mask.png")
    diagnostics={};uv_info["primitives"]=[]
    for name,(mat,prims) in nodes.items():
        across=[]; eye=next((s for s in eye_moves if name in ["Lens "+s,"Realtime Eyeball "+s]),None)
        for pr in prims:
            attrs=pr["attributes"];pos=g.array(attrs["POSITION"]);n_local=g.array(attrs["NORMAL"])
            wp=transform(pos,mat);n_world=unit(n_local@np.linalg.inv(mat[:3,:3]))
            if eye:mod=wp+eye_moves[eye][1];nmod=n_world
            elif name in ["Teeth","Tongue"]:mod=wp+oral_shift;nmod=n_world
            else:mod,nmod,_,_=field.apply(wp,n_world)
            write_attr(g,attrs["POSITION"],transform(mod,np.linalg.inv(mat)),limits=True)
            if not eye and name not in ["Teeth","Tongue"]:
                write_attr(g,attrs["NORMAL"],unit(nmod@mat[:3,:3]))
            if name=="Head":
                photo,confidence=skin_uv(mod,nmod)
                if "TEXCOORD_1" in attrs or "_PORTRAIT_WEIGHT" in attrs:raise ValueError("Existing portrait channels on source asset")
                attrs["TEXCOORD_1"]=g.add(photo,5126,34962)
                attrs["_PORTRAIT_WEIGHT"]=g.add(confidence[:,None],5126,34962)
                uv_info["primitives"].append({"vertices":len(mod),"nonzeroWeight":int(np.count_nonzero(confidence)),
                    "weightAboveHalf":int(np.count_nonzero(confidence>.5)),"maximumWeight":float(confidence.max()),
                    "maxWeightBelowNeckCutoff":float(confidence[mod[:,1] < uv_info["chinYmm"]-5].max(initial=0)),
                    "maxWeightBehindGate":float(confidence[mod[:,2] < -78].max(initial=0))})
            across.extend(np.linalg.norm(mod-wp,axis=1).tolist())
        diagnostics[name]={"vertices":len(across),"maxDisplacementMm":max(across),
             "rule":"common rigid translation, scale 1" if eye or name in ["Teeth","Tongue"] else "smooth canonical XY field"}
    tmp=output.with_suffix(".temporary.glb");g.write(tmp);tmp.replace(output)
    check=Gltf(output);orig=Gltf(args.source_glb)
    protected={i for _,(_,prims) in nodes_world(orig.doc).items() for pr in prims for i in [pr["indices"],*[
        index for semantic,index in pr["attributes"].items() if semantic not in ("POSITION","NORMAL")]]}
    if any(not np.array_equal(orig.array(i),check.array(i)) for i in protected):raise AssertionError("Original topology or UV changed")
    verify={"maxReserializedDepthErrorMm":0.,"eyes":{}}
    for name,(m,original_prims) in nodes_world(orig.doc).items():
        for original_pr,now_pr in zip(original_prims,nodes_world(check.doc)[name][1]):
            a=transform(orig.array(original_pr["attributes"]["POSITION"]),m)
            b=transform(check.array(now_pr["attributes"]["POSITION"]),m)
            verify["maxReserializedDepthErrorMm"]=max(verify["maxReserializedDepthErrorMm"],float(np.abs((b-a)[:,2]).max()))
            side=next((s for s in eye_moves if name in ["Lens "+s,"Realtime Eyeball "+s]),None)
            if side:
                error=np.linalg.norm((b-a)-eye_moves[side][1],axis=1)
                verify["eyes"][name]={"maxDeviationFromSameSideRigidTranslationMm":float(error.max())}
                if error.max()>.0001:raise AssertionError("Eye/lens changed shape")
            if name=="Head":
                attrs=now_pr["attributes"]
                uv=check.array(attrs["TEXCOORD_1"]);cw=check.array(attrs["_PORTRAIT_WEIGHT"])
                assert np.isfinite(uv).all() and np.isfinite(cw).all() and uv.min()>=0 and uv.max()<=1 and cw.max()>.5
    if verify["maxReserializedDepthErrorMm"]>.0001:raise AssertionError("Source depth changed")
    prior_eye=np.linalg.norm(eye_moves["Left"][0]-eye_moves["Right"][0])
    fitted_eye=np.linalg.norm(sum(eye_moves["Left"])-sum(eye_moves["Right"]))
    verify.update(sourceEyeCenterDistanceMm=float(prior_eye),fittedEyeCenterDistanceMm=float(fitted_eye))
    verify["maxLidPositionChangeRelativeToItsGlobeMm"]={}
    for side,ring in zip(["Right","Left"],EYES):
        ii=[i for i in ring if valid[i]]
        d=field.apply(src[ii])[0]-src[ii]-eye_moves[side][1]
        verify["maxLidPositionChangeRelativeToItsGlobeMm"][side]=float(np.linalg.norm(d,axis=1).max())
    verify["irisHoldoutReprojectionPx"]={str(i):{"side":s,"before":float(np.linalg.norm(target_project(src[i:i+1])[0]-target_xy[i])),
        "after":float(np.linalg.norm(target_project(src[i:i+1]+eye_moves[s][1])[0]-target_xy[i]))} for i,s in iris_side.items()}
    iv=np.array([i for i in ids_all if valid[i]])
    adapted,_,_,_=field.apply(src[iv]);p0=target_project(src[iv]);p1=target_project(adapted)
    idx={int(i):j for j,i in enumerate(iv)}
    def metrics(indices):
        ii=[idx[i] for i in indices if i in idx]
        return {"beforePx":summarize(np.linalg.norm(p0[ii]-target_xy[iv[ii]],axis=1)),
                "afterPx":summarize(np.linalg.norm(p1[ii]-target_xy[iv[ii]],axis=1))}
    groups={key:{"all":metrics(v),"heldOut":metrics([i for i in v if i not in control and i not in pose_ids])} for key,v in FEATURES.items()}
    ref=Image.open(args.reference).convert("RGB");overlay=ref.copy();draw=ImageDraw.Draw(overlay)
    for i,j in idx.items():
        a=tuple(p0[j]);b=tuple(p1[j]);c=tuple(target_xy[i])
        draw.line((a,b),fill=(198,138,26),width=1)
        draw.ellipse((c[0]-2,c[1]-2,c[0]+2,c[1]+2),outline=(42,200,244))
        draw.ellipse((b[0]-1,b[1]-1,b[0]+1,b[1]+1),fill=(80,255,93))
    x0,y0=np.min(target_xy[iv],axis=0);x1,y1=np.max(target_xy[iv],axis=0)
    overlay.crop((int(x0-35),int(y0-35),int(x1+35),int(y1+35))).save(args.out/"identity-fit-overlay.png")
    report={"candidate":output.name,"candidateSHA256":sha(output),"sourceGLB":str(args.source_glb),"sourceSHA256":sha(args.source_glb),
        "referenceSHA256":sha(args.reference),"portraitLandmarksSHA256":sha(args.target_landmarks),"sourceRender":str(args.source_render),
        "sourceRenderSHA256":sha(args.source_render),"sourceCameraSHA256":sha(args.source_camera),"landmarkerSHA256":sha(MODEL_TASK),
        "method":"Calibrated source visibility, regularized rigid portrait-camera pose, then a bounded smooth canonical XY field. Surface normal changes follow its inverse-transpose Jacobian.",
        "sourceRenderSize":size,"portraitSize":[target["width"],target["height"]],"camera":camera,
        "sourceSurfaceCount":len(iv),"sourceLandmarksMissed":[i for i in ids_all if not valid[i]],"sourceHitTolerancePx":tolerance,
        "lidSurfaceOcclusionCorrections":corrected,
        "controlIds":control.tolist(),"winsorizedControlIds":clamped,"gain":field.gain,
        "sampledPrincipalScaleRange":[low,high],"sampledMaximumSkinMovementMm":maxmove,
        "poseOnly":metrics(pose_ids),"fitControls":metrics(control),"heldOut":metrics([i for i in iv if i not in control and i not in pose_ids]),
        "byRegion":groups,"eyeRigidMotions":{s:{"centerMm":p.tolist(),"translationMm":d.tolist(),"scale":1.0} for s,(p,d) in eye_moves.items()},
        "oralRigidTranslationMm":oral_shift.tolist(),"parts":diagnostics,"originalUVIndexAndOtherAttributesRemainExact":True,
        "serializedGeometryChecks":verify,
        "headPhotoProjection":{"semantics":{"TEXCOORD_1":"Original reference image normalized x/width, y/height, top-left origin; clamp outside the image.",
            "_PORTRAIT_WEIGHT":"Float32 [0,1]. Three.js custom attribute _portrait_weight. Skin and outer lip ramp; eye apertures, eyebrows, inner mouth, ears, rear head and neck suppressed."},
            "referenceImage":"reference/model.png","referenceTextureFlipY":False,"method":"Fitted portrait camera projected from the output geometry; front-facing visibility and distance-to-exclusion masks.",
            **uv_info},
        "depth":"Canonical Z change is 0 mm for every vertex. Single frontal portrait does not measure depth of the nose, lips, eyelids, eye sockets, or rear skull. Original scan depth is the adopted prior; no numerical uncertainty interval can be recovered from this photo.",
        "limitations":["Focal length and portrait subject eye spacing are unknown. Source scale is the existing 63 mm calibration.",
        "Rim, brow and mouth detector locations are expression/lighting dependent. Real identity and neutral expression cannot be separated from this image.",
        "Holdout points use the same two images and same landmark detector; they measure registration consistency, not biometric identity or independent multi-view accuracy.",
        "Hair, skin pigmentation and reference-specific surface microgeometry are outside this geometric fit."],
        "overlayLegend":"cyan rings: portrait landmarks; amber line: source to fitted projection; green centers: fitted landmarks"}
    (args.out/"identity-fit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (args.out/"source-render-landmarks.json").write_text(json.dumps(source,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"candidate":str(output),"controls":len(control),"heldOut":report["heldOut"],"eyeMoves":report["eyeRigidMotions"],"limits":[low,high,maxmove]},ensure_ascii=False))


if __name__=="__main__":
    main()
