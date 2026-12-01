"""Build the photo-fitted, animatable close-up actor and its canonical graph data.

Run with the project Python. Blender's --blender-stage is used for the editable scene and renders.
"""
import argparse
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache'
OUT = ROOT / 'assets' / 'detail'
MODEL = ROOT / 'assets' / 'detailed-actor.glb'
BLENDER = Path('F:/Blender/Blender 5.2/blender.exe')
DTYPES = {5120:'i1', 5121:'u1', 5122:'<i2', 5123:'<u2', 5125:'<u4', 5126:'<f4'}
TYPES = {'SCALAR':1, 'VEC2':2, 'VEC3':3, 'VEC4':4, 'MAT4':16}


class Gltf:
    def __init__(self, path):
        raw = path.read_bytes()
        size = struct.unpack_from('<I',raw,12)[0]
        self.doc = json.loads(raw[20:20+size]); self.data = bytearray(raw[28+size:]); self.dirty = set()

    def read_view(self, view_id, dtype, width, count, offset=0):
        v = self.doc['bufferViews'][view_id]; start=v.get('byteOffset',0)+offset
        step = v.get('byteStride', np.dtype(dtype).itemsize*width)
        return np.ndarray((count,width), dtype, buffer=self.data, offset=start, strides=(step,np.dtype(dtype).itemsize)).copy()

    def array(self, index):
        a=self.doc['accessors'][index]; n=a['count']; w=TYPES[a['type']]; dt=DTYPES[a['componentType']]
        vals=self.read_view(a['bufferView'],dt,w,n,a.get('byteOffset',0)) if 'bufferView' in a else np.zeros((n,w),dt)
        if 'sparse' in a:
            s=a['sparse']; i=s['indices']; v=s['values']; k=s['count']
            ii=self.read_view(i['bufferView'],DTYPES[i['componentType']],1,k,i.get('byteOffset',0)).ravel()
            vals[ii]=self.read_view(v['bufferView'],dt,w,k,v.get('byteOffset',0))
        return vals

    def view(self, raw, target=None):
        while len(self.data)%4: self.data.append(0)
        view={'buffer':0,'byteOffset':len(self.data),'byteLength':len(raw)}
        if target: view['target']=target
        self.data.extend(raw); self.doc['bufferViews'].append(view); return len(self.doc['bufferViews'])-1

    def add(self, vals, component=5126, target=None, sparse=False, limits=False):
        a=np.ascontiguousarray(vals,dtype=DTYPES[component]); a=a.reshape(len(a),-1); n,w=a.shape
        typ=next(k for k,v in TYPES.items() if v==w); acc={'componentType':component,'type':typ,'count':n}
        nz=np.flatnonzero(np.any(a!=0,axis=1)) if sparse else None
        if sparse and len(nz)<.68*n:
            if len(nz):
                idx_component=5123 if n<=65535 else 5125
                acc['sparse']={'count':len(nz),'indices':{'bufferView':self.view(nz.astype(DTYPES[idx_component]).tobytes()),'componentType':idx_component},'values':{'bufferView':self.view(a[nz].tobytes())}}
        else: acc['bufferView']=self.view(a.tobytes(),target)
        if limits: acc.update(min=a.min(axis=0).tolist(),max=a.max(axis=0).tolist())
        self.doc['accessors'].append(acc); return len(self.doc['accessors'])-1

    def texture(self, name, image_bytes, mime='image/png', repeat=False):
        d=self.doc; d['images'].append({'name':name,'mimeType':mime,'bufferView':self.view(image_bytes)})
        samplers=d.setdefault('samplers',[]); sampler={'magFilter':9729,'minFilter':9987,'wrapS':10497 if repeat else 33071,'wrapT':10497 if repeat else 33071}
        if sampler not in samplers: samplers.append(sampler)
        d['textures'].append({'name':name,'source':len(d['images'])-1,'sampler':samplers.index(sampler)}); return len(d['textures'])-1

    def write(self, path):
        d=self.doc; d['buffers'][0]['byteLength']=len(self.data)
        raw=json.dumps(d,ensure_ascii=False,separators=(',',':')).encode(); raw+=b' ' * ((-len(raw))%4)
        payload=bytes(self.data); payload+=b'\0'*((-len(payload))%4)
        path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(raw)+len(payload),len(raw),0x4e4f534a)+raw+struct.pack('<II',len(payload),0x004e4942)+payload)


def inspect_source():
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g=Gltf(ROOT/'assets/reference-actor.glb'); d=g.doc
    for i,m in enumerate(d['meshes']):
        pr=m['primitives'][0]; names=m.get('extras',{}).get('targetNames',[])
        print('MESH',i,m.get('name'),[(n.get('name'),n.get('skin')) for n in d['nodes'] if n.get('mesh')==i],pr['attributes'],pr.get('material'),len(names),names[:5]);
    p=d['meshes'][0]['primitives'][0]; x=g.array(p['attributes']['POSITION']); f=g.array(p['indices']).reshape(-1,3)
    u,inv=np.unique(x.round(6),axis=0,return_inverse=True); t=inv[f]
    ed=np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),axis=1); ed,ct=np.unique(ed,axis=0,return_counts=True); edges=ed[ct==1]
    graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(u),len(u))); _,groups=connected_components(graph,directed=False)
    for group in np.unique(groups[edges]):
        pts=u[(groups==group)]; mi=pts.min(0); ma=pts.max(0)
        if mi[1]>1.29: print('BOUNDARY',len(pts),mi.round(5),ma.round(5),pts.mean(0).round(5));
    print('MATERIALS',[(m.get('name'),m.get('pbrMetallicRoughness'),m.get('alphaMode'),m.get('normalTexture')) for m in d['materials']]);print('extensions',d.get('extensionsUsed'))


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def smooth(t):
    t=np.clip(t,0,1); return t*t*(3-2*t)


def normals(p, f):
    n=np.zeros_like(p); v=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
    for i in range(3): np.add.at(n,f[:,i],v)
    return unit(n)


def primitive(g, mi):
    m=g.doc['meshes'][mi]; pr=m['primitives'][0]
    triangles=g.array(pr['indices']).ravel().reshape(-1,3)
    used, inv=np.unique(triangles,return_inverse=True)
    a={k:g.array(v)[used].copy() for k,v in pr['attributes'].items()}
    target_names=m.get('extras',{}).get('targetNames',[])
    morph={k:g.array(t['POSITION'])[used] for k,t in zip(target_names,pr.get('targets',[]))}
    return pr,a,inv.reshape(-1,3),morph


def replace_primitive(g, mi, a, f, morph, name):
    m=g.doc['meshes'][mi]; pr=m['primitives'][0]; m['name']=name
    for node in g.doc['nodes']:
        if node.get('mesh')==mi: node['name']=name
    for key,val in a.items():
        pr['attributes'][key]=g.add(val,5123 if key=='JOINTS_0' else 5126,34962,limits=key=='POSITION')
    pr['indices']=g.add(f.ravel(),5123 if len(a['POSITION'])<65536 else 5125,34963)
    if morph:
        names=m['extras']['targetNames']; pr['targets']=[{'POSITION':g.add(morph[k],sparse=True,limits=True)} for k in names]
        if name=='DH_Skin':
            for key,tg in zip(names,pr['targets']):
                ds=normals(a['POSITION']+morph[key],f)-a['NORMAL']
                ds[abs(ds)<1.0e-5]=0
                tg['NORMAL']=g.add(ds,sparse=True)


def read_points(path):
    record=json.loads(path.read_text(encoding='utf8'))
    return np.asarray(record['landmarks'])[:,:2]*[record['width'],record['height']]


LIDS=[[33,246,161,160,159,158,157,173,133],[33,7,163,144,145,153,154,155,133],
      [362,398,384,385,386,387,388,466,263],[362,382,381,380,374,373,390,249,263]]
LIPS=[[78,191,80,81,82,13,312,311,310,415,308],[78,95,88,178,87,14,317,402,318,324,308]]
OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]


def references():
    from landmarks import measure
    neutral=CACHE/'detail-neutral-landmarks.json'; gen=CACHE/'detail-generated-landmarks.json'
    for image,path in [(CACHE/'neutral-face.png',neutral),(ROOT/'reference/detail/front-neutral.png',gen)]:
        if not path.exists(): path.write_text(json.dumps(measure(image,CACHE/'face_landmarker.task')))
    pix=read_points(neutral); obs=read_points(CACHE/'portrait-landmarks.json'); ref=read_points(gen)
    cam=np.array(json.loads((CACHE/'calibration.json').read_text()))
    est=np.array(json.loads((CACHE/'fitted-mesh.json').read_text())['mapping'])
    xy=np.stack([(pix[:468,0]-cam[3,0]-cam[2,0]*est[:,2])/cam[0,0],
                 (pix[:468,1]-cam[3,1]-cam[2,1]*est[:,2])/cam[1,1]],axis=-1)
    # Align the observed identity to the physical eye-to-eye distance of the existing skull.
    eyes=[468,473]; delta=pix[473]-pix[468]; scale=np.linalg.norm(delta)/np.linalg.norm(obs[473]-obs[468])
    ang=np.arctan2(delta[1],delta[0])-np.arctan2(*(obs[473]-obs[468])[::-1])
    r=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
    framed=(obs-obs[eyes].mean(0))@r.T*scale+pix[eyes].mean(0)
    target=xy+((framed[:468]-pix[:468])/[cam[0,0],cam[1,1]])
    return xy,target,obs,ref,est


def face_warp(p,src,target):
    from scipy.spatial import cKDTree
    dist, ids=cKDTree(src).query(p[:,:2],k=14)
    weight=np.exp(-.5*(dist/.012)**2)/(.000014+dist**2); weight/=np.maximum(weight.sum(1,keepdims=True),1e-20)
    delta=np.einsum('ij,ijk->ik',weight,(target-src)[ids])
    w=smooth((p[:,2]-.035)/.075)*smooth((p[:,1]-1.286)/.035)*smooth((1.505-p[:,1])/.045)
    delta=np.clip(delta,-.012,.012)*w[:,None]*.90
    result=p.copy(); result[:,:2]+=delta
    return result


def refine(attributes, tri, morphs):
    """Conforming midpoint split with PN curvature correction, preserving bindings and morph channels."""
    p=attributes['POSITION']; n=attributes['NORMAL']
    pairs=np.stack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]],axis=1)
    all_edges,index=np.unique(np.sort(pairs,axis=2).reshape(-1,2),axis=0,return_inverse=True)
    mid=p[all_edges].mean(1); leng=np.linalg.norm(p[all_edges[:,0]]-p[all_edges[:,1]],axis=1)
    eyes=((abs(mid[:,0])-.027)/.032)**2+((mid[:,1]-1.408)/.017)**2<1
    mouth=(mid[:,0]/.035)**2+((mid[:,1]-1.35)/.021)**2<1
    head=(abs(mid[:,0])<.090)&(mid[:,1]>1.300)&(mid[:,1]<1.49)&(mid[:,2]>.045)
    add=(mid[:,2]>.093)&((eyes|mouth)&(leng>.00135)) | (head&(leng>.0045))
    if not np.any(add):return attributes,tri,morphs
    e=all_edges[add]; a,b=e.T
    new_edges=np.full(len(all_edges),-1); new_edges[add]=np.arange(len(e))+len(p)
    children=new_edges[index].reshape(-1,3); newtri=[]
    for (v0,v1,v2),(ab,bc,ca) in zip(tri.tolist(),children.tolist()):
        mask=(ab>=0)+2*(bc>=0)+4*(ca>=0)
        choices={0:[(v0,v1,v2)],1:[(v0,ab,v2),(ab,v1,v2)],2:[(v1,bc,v0),(bc,v2,v0)],4:[(v2,ca,v1),(ca,v0,v1)],
          3:[(ab,v1,bc),(v0,ab,bc),(v0,bc,v2)],6:[(bc,v2,ca),(v1,bc,ca),(v1,ca,v0)],
          5:[(ca,v0,ab),(v2,ca,ab),(v2,ab,v1)],7:[(v0,ab,ca),(ab,v1,bc),(ca,bc,v2),(ab,bc,ca)]}
        newtri.extend(choices[mask])
    d=p[b]-p[a]; na=n[a]; nb=n[b]
    curved=.125*((np.sum(d*nb,axis=1)[:,None])*nb-(np.sum(d*na,axis=1)[:,None])*na)
    curved*=np.clip(np.einsum('ij,ij->i',na,nb),0,1)[:,None]
    for k in list(attributes):
        if k in ('JOINTS_0','WEIGHTS_0'):continue
        v=attributes[k]; new=(v[a]+v[b])*.5
        if k=='POSITION':new+=curved
        if k=='NORMAL':new=unit(new)
        attributes[k]=np.concatenate([v,new]).astype('f')
    joints=attributes['JOINTS_0']; weights=attributes['WEIGHTS_0']; js=[];ws=[]
    for ja,jb,wa,wb in zip(joints[a],joints[b],weights[a],weights[b]):
        acc={}
        for j,v in zip(np.r_[ja,jb],np.r_[wa,wb]):acc[int(j)]=acc.get(int(j),0)+v
        best=sorted(acc,key=acc.get,reverse=True)[:4]; vals=np.asarray([acc[j] for j in best]);vals=vals/max(vals.sum(),1e-9)
        js.append(best+[0]*(4-len(best)));ws.append(vals.tolist()+[0]*(4-len(best)))
    attributes['JOINTS_0']=np.concatenate([joints,np.asarray(js,dtype=joints.dtype)])
    attributes['WEIGHTS_0']=np.concatenate([weights,np.asarray(ws,dtype='f')])
    for k,v in morphs.items():morphs[k]=np.concatenate([v,(v[a]+v[b])*.5])
    return attributes,np.asarray(newtri,'i'),morphs


def image_bytes(image,fmt='PNG',quality=93):
    from PIL import Image
    b=io.BytesIO(); Image.fromarray(image).save(b,format=fmt,quality=quality); return b.getvalue()


def add_texture(g,filename,image,fmt='PNG',repeat=False):
    data=image_bytes(image,fmt);(OUT/filename).write_bytes(data)
    return g.texture(filename,data, 'image/jpeg' if fmt=='JPEG' else 'image/png',repeat)


def uv_reproject(g,attrs,tri,src,obs,genpoints,refined,ref_faces,morph,ind):
    """Reproject observed identity plus band-limited texture detail into the neutral 3D skin UV."""
    import cv2
    from scipy.interpolate import LinearNDInterpolator
    from PIL import Image
    im=np.array(Image.open(ROOT/'reference/model.png').convert('RGB'))
    detail=np.array(Image.open(ROOT/'reference/detail/front-neutral.png').convert('RGB'))
    n=3072
    skin=np.array(Image.open(CACHE/'skin-base.png').convert('RGB').resize((n,n),Image.Resampling.LANCZOS))
    grays=cv2.cvtColor(detail,cv2.COLOR_RGB2GRAY).astype('f')
    high=np.clip(grays-cv2.GaussianBlur(grays,(0,0),2.2),-14,14)
    skinmask=np.zeros(im.shape[:2],np.uint8);cv2.fillPoly(skinmask,[obs[OVAL].round().astype('i')],255)
    for u,l in [(0,1),(2,3)]:
        cv2.fillPoly(skinmask,[obs[LIDS[u]+LIDS[l][-2:0:-1]].round().astype('i')],0)
    cv2.fillPoly(skinmask,[obs[LIPS[0]+LIPS[1][-2:0:-1]].round().astype('i')],0)
    # The source skin is contiguous across the hairline and temples. Feather the observed photograph
    # in image space, and extrapolate its mapping across triangles which straddle the fitted hull.
    exterior=np.zeros(im.shape[:2],np.uint8);cv2.fillPoly(exterior,[obs[OVAL].round().astype('i')],255)
    border=cv2.distanceTransform(exterior,cv2.DIST_L2,5)
    alpha=smooth((border-1)/46)*np.minimum(1,cv2.distanceTransform(skinmask,cv2.DIST_L2,5)/6)
    xy=attrs['POSITION'][:,:2]
    from scipy.spatial import cKDTree
    def project(labels):
        af=np.linalg.lstsq(np.c_[src,np.ones(len(src))],labels[:468],rcond=None)[0]
        nominal=np.c_[xy,np.ones(len(xy))]@af
        fitted=LinearNDInterpolator(src,labels[:468],fill_value=np.nan)(xy)
        missing=~np.isfinite(fitted[:,0])
        _,ix=cKDTree(src).query(xy[missing]);offset=labels[:468]-np.c_[src,np.ones(len(src))]@af
        fitted[missing]=nominal[missing]+offset[ix]
        return fitted
    observed=project(obs); synthetic=project(genpoints)
    uv=attrs['TEXCOORD_0']*(n-1); pos=attrs['POSITION']; norm=attrs['NORMAL']
    count=0
    for face in tri:
        q=pos[face]; op=observed[face]; hp=synthetic[face]
        if q[:,1].max()<1.29 or q[:,2].max()<.027:continue
        facing=norm[face,2].mean(); wface=smooth((facing+.08)/.68)*smooth((q[:,2].mean()-.030)/.050)
        if wface<.01:continue
        dst=uv[face].astype('f'); x,y,w,h=cv2.boundingRect(dst)
        if min(x,y)<0 or x+w>n or y+h>n or min(w,h)<1:continue
        local=dst-[x,y]; aff=cv2.getAffineTransform(local.astype('f'),op.astype('f')); aff2=cv2.getAffineTransform(local.astype('f'),hp.astype('f'))
        flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP
        col=cv2.warpAffine(im,aff,(w,h),flags=flags).astype('f')
        # Different identity references supply microcontrast only. All low-frequency color comes from original.
        hi=cv2.warpAffine(high,aff2,(w,h),flags=flags); col+=hi[:,:,None]*.75
        col=np.clip(col*1.025+[2.,.5,0.],0,255)
        cov=cv2.warpAffine(alpha,aff,(w,h),flags=flags)*wface
        mask=np.zeros((h,w),np.uint8); cv2.fillConvexPoly(mask,np.rint(local).astype('i'),1)
        cov=(cov*mask)[:,:,None]; block=skin[y:y+h,x:x+w]
        block[:]=np.rint(block*(1-cov)+col*cov).astype(np.uint8);count+=1
    apply_closed_lid_albedo(skin,refined,ref_faces,morph,ind)
    mat=g.doc['materials'][0];mat['name']='Dermis · portrait albedo and microrelief'
    base=add_texture(g,'skin-identity.jpg',skin,'JPEG');mat['pbrMetallicRoughness']['baseColorTexture']={'index':base}
    return count


def apply_closed_lid_albedo(atlas,attrs,faces,morph,indices):
    """Fit the exposed upper lid in its extended pose so it can fold without stretching iris pixels."""
    import cv2
    from scipy.ndimage import gaussian_filter1d
    from landmarks import measure
    from PIL import Image
    fn=ROOT/'reference/detail/front-closed.png';cal=CACHE/'detail-closed-landmarks.json'
    if not cal.exists():cal.write_text(json.dumps(measure(fn,CACHE/'face_landmarker.task')))
    pix=read_points(cal);image=np.array(Image.open(fn).convert('RGB')); gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('f')
    p=attrs['POSITION'];uv=attrs['TEXCOORD_0']*(len(atlas)-1)
    for j in (0,2):
        key='eyeBlink'+('Right' if j==0 else 'Left');delta=morph[key];closed=p+delta
        upper=indices[LIDS[j]];lower=indices[LIDS[j+1]]
        chain=(closed[upper]+closed[lower])*.5;photo=(pix[LIDS[j]]+pix[LIDS[j+1]])*.5
        order=np.argsort(chain[:,0]);chain=chain[order];photo=photo[order]
        left,right=chain[[0,-1],0];span=right-left
        refx,refy=photo.T
        columns=np.arange(max(0,int(refx.min())-12),min(image.shape[1],int(refx.max())+13))
        proposed=np.interp(columns,refx,refy);search=np.arange(-10,10)
        ysample=np.clip(np.rint(proposed[:,None]+search).astype('i'),0,image.shape[0]-1)
        line=proposed+search[np.argmin(gray[ysample,columns[:,None]],axis=1)]
        line=gaussian_filter1d(line,3.1)
        factor=(refx[-1]-refx[0])/span
        x=closed[:,0]; s=(x-left)/span
        closeline=np.interp(x,chain[:,0],chain[:,1]); height=closed[:,1]-closeline
        dx=(x-left)*factor+refx[0];line_y=np.interp(dx,columns,line)
        # Only soft tissue above the lash roots receives this source. Lashes are separate geometry.
        dy=line_y-np.maximum(height,0)*factor-2.4
        xy=np.stack([dx,dy],axis=1).astype('f')
        w=smooth((s+.09)/.15)*smooth((1.09-s)/.15)*smooth((height+.00055)/.00130)*smooth((.0147-height)/.004)
        w*=smooth((closed[:,2]-.105)/.014)*smooth((np.linalg.norm(delta,axis=1)-.00012)/.0017)
        valid=(w[faces].max(1)>.025)&(w[faces].mean(1)>.015)
        for f in faces[valid]:
            to=uv[f].astype('f');ix,iy,ww,hh=cv2.boundingRect(to)
            if min(ix,iy)<0 or ix+ww>len(atlas) or iy+hh>len(atlas) or min(ww,hh)<1:continue
            local=(to-[ix,iy]).astype('f');aff=cv2.getAffineTransform(local,xy[f])
            col=cv2.warpAffine(image,aff,(ww,hh),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP).astype('f')
            m=np.zeros((hh,ww),np.uint8);cv2.fillConvexPoly(m,np.rint(local).astype('i'),255)
            W=(m.astype('f')/255*w[f].mean())[:,:,None];block=atlas[iy:iy+hh,ix:ix+ww]
            block[:]=np.clip(block*(1-W)+(col*[1.00,.988,.982]+[1,1,1])*W,0,255).astype('uint8')


def microrelief(g):
    import cv2
    rng=np.random.default_rng(961);n=512
    h=np.zeros((n,n),'f')
    for _ in range(2200):
        x,y=rng.integers(0,n,2);r=rng.uniform(.85,2.8);aspect=rng.uniform(.55,1.22)
        e=int(4*r)+1;yy,xx=np.mgrid[-e:e+1,-e:e+1];d=(xx/r)**2+(yy/(r*aspect))**2
        bump=(-np.exp(-d*.8)+.20*np.exp(-((np.sqrt(d)-1.4)/.48)**2))*rng.uniform(.22,.8)
        h[np.ix_((y+np.arange(-e,e+1))%n,(x+np.arange(-e,e+1))%n)]+=bump
    h+=cv2.GaussianBlur(rng.normal(0,.15,(n,n)).astype('f'),(0,0),.64)
    dx=(np.roll(h,-1,1)-np.roll(h,1,1))*.62;dy=(np.roll(h,-1,0)-np.roll(h,1,0))*.62
    nm=np.clip((unit(np.stack([-dx,dy,np.ones_like(h)],-1))*.5+.5)*255,0,255).astype('uint8')
    gray=np.ones((n,n,3),'uint8')*255;gray[:,:,1]=np.clip((.53+.04*h)*255,100,172).astype('uint8');gray[:,:,2]=0
    m=g.doc['materials'][0]; norm=add_texture(g,'skin-micro-normal.png',nm,repeat=True); rough=add_texture(g,'skin-micro-roughness.png',gray,repeat=True)
    tr={'KHR_texture_transform':{'scale':[14,14]}}
    m['normalTexture']={'index':norm,'scale':.63,'extensions':tr}
    m['pbrMetallicRoughness'].update(roughnessFactor=.92,metallicRoughnessTexture={'index':rough,'extensions':tr})
    ext=g.doc.setdefault('extensionsUsed',[])
    if 'KHR_texture_transform' not in ext:ext.append('KHR_texture_transform')


def material(g,name,col,rough,texture=None,**extras):
    m={'name':name,'pbrMetallicRoughness':{'baseColorFactor':list(col),'metallicFactor':0.,'roughnessFactor':rough},**extras}
    if texture is not None:m['pbrMetallicRoughness']['baseColorTexture']={'index':texture}
    g.doc['materials'].append(m);return len(g.doc['materials'])-1


def extension(g,name):
    used=g.doc.setdefault('extensionsUsed',[])
    if name not in used:used.append(name)


def specular(g,mat,value):
    extension(g,'KHR_materials_specular')
    g.doc['materials'][mat].setdefault('extensions',{})['KHR_materials_specular']={'specularFactor':value}


def surface(g,name,pos,tri,uv,mat,morphs=None,colors=None):
    d=g.doc; p=np.asarray(pos,'f'); f=np.asarray(tri,'i'); nn=normals(p,f)
    head=next(i for i,n in enumerate(d['skins'][0]['joints']) if d['nodes'][n]['name'].endswith('Head'))
    j=np.zeros((len(p),4),'uint16');j[:,0]=head;wt=np.zeros((len(p),4),'f');wt[:,0]=1
    attr={'POSITION':g.add(p,target=34962,limits=True),'NORMAL':g.add(nn,target=34962),'TEXCOORD_0':g.add(uv,target=34962),'JOINTS_0':g.add(j,5123,34962),'WEIGHTS_0':g.add(wt,target=34962)}
    if colors is not None:attr['COLOR_0']=g.add(colors,target=34962)
    pr={'attributes':attr,'indices':g.add(f.ravel(),5123 if len(p)<65536 else 5125,34963),'material':mat}
    m={'name':name,'primitives':[pr]}
    if morphs:
        m.update(extras={'targetNames':list(morphs)},weights=[0.]*len(morphs))
        pr['targets']=[{'POSITION':g.add(v,sparse=True,limits=True)} for v in morphs.values()]
    mi=len(d['meshes']);d['meshes'].append(m);ni=len(d['nodes']);d['nodes'].append({'name':name,'mesh':mi,'skin':0});d['nodes'][0]['children'].append(ni)
    return mi


def circular_patch(center,rx,ry,rz,end,rows,cols,bias=0):
    a=np.linspace(0,2*np.pi,cols+1); phi=np.linspace(.0001,end,rows+1);th,ph=np.meshgrid(a,phi)
    p=np.stack([rx*np.sin(ph)*np.cos(th),ry*np.sin(ph)*np.sin(th),rz*np.cos(ph)+bias],axis=-1).reshape(-1,3)+center
    uv=np.stack([.5+.496*np.sin(ph)*np.cos(th)/np.sin(end),.5-.496*np.sin(ph)*np.sin(th)/np.sin(end)],-1).reshape(-1,2)
    f=[]
    for j in range(rows):
        for i in range(cols):
            k=j*(cols+1)+i; f.extend([(k,k+cols+1,k+cols+2),(k,k+cols+2,k+1)])
    return p,np.asarray(f),uv


def gaze_deltas(p,center,side):
    from scipy.spatial.transform import Rotation
    out={}
    for name,axis,angle in [('Up',[1,0,0],-.29),('Down',[1,0,0],.28),('In',[0,1,0],-.33 if side=='Left' else .33),('Out',[0,1,0],.34 if side=='Left' else -.34)]:
        rot=Rotation.from_rotvec(np.array(axis)*angle);out['eyeLook'+name+side]=rot.apply(p-center)+center-p
    return out


# Model-space metres. The geometric limbus is shared by the opaque sclera and clear cornea.
OPTICS={'globeHorizontalRadius':.01325,'globeVerticalRadius':.01250,'globeAxialRadius':.01155,
        'irisOuterRadius':.00582,'pupilRadiusAtRest':.00240,'pupilRadiusRangePerUnit':.00110,
        'anteriorCornealRadius':.00780,'posteriorCornealRadius':.00680,'cornealCentralThickness':.00051,
        'cornealIor':1.376,'aqueousIor':1.336,'irisPlaneOffset':.00965}


def eye_materials(g,obs):
    from PIL import Image
    import cv2
    from scipy.ndimage import gaussian_filter1d
    rng=np.random.default_rng(8671);n=768
    yy,xx=np.mgrid[:n,:n];x=(xx-(n-1)/2)/((n-1)/2);y=-(yy-(n-1)/2)/((n-1)/2)
    r=np.hypot(x,y);th=np.arctan2(y,x); photo=np.array(Image.open(ROOT/'reference/model.png').convert('RGB'))
    color=[]
    for c,ring in [(468,[469,470,471,472]),(473,[474,475,476,477])]:
        pc=obs[c];rad=np.mean(np.linalg.norm(obs[ring]-pc,axis=1));sy,sx=np.ogrid[:photo.shape[0],:photo.shape[1]]
        rr=np.hypot(sx-pc[0],sy-pc[1])/rad
        color.extend(photo[(rr>.54)&(rr<.80)].tolist())
    base=np.clip(np.median(color,0),[62,44,33],[91,65,53]); frac=(r-.39)/.61
    def fiber(scale,ang):
        knots=rng.normal(0,1,scale);a=(ang/(2*np.pi)%1)*scale
        return np.interp(a,np.arange(scale+1),np.r_[knots,knots[0]])
    warped=th+.025*np.sin(9*th+4.7*r)+.013*np.sin(23*th-9*r)+.009*np.sin(th*5+r*18)
    warp2=th-.018*np.sin(14*th+2*r)+.019*np.sin(r*13-th*4)
    long=fiber(127,warped);fine=fiber(487,warp2)
    collarette=.57+.033*np.sin(9*th)+.018*np.sin(23*th+1.1)
    ridges=np.maximum(0,long)*(.75+.25*np.sin(6*r))+.38*fine
    crypts=np.maximum(0,-fiber(92,th+.013*np.sin(7*r)))**1.6*np.exp(-((r-collarette-.027)/.075)**2)
    arc=np.sin(91*r+3*np.sin(th*8)+1.1*np.sin(th*17))*smooth((r-.70)/.15)
    shade=10+7.6*ridges-12*crypts+2.0*arc+8*np.exp(-((r-collarette)/.031)**2)
    shade-=30*smooth((r-.865)/.125)+10*(1-smooth((r-.39)/.085))
    col=base+[0,0,0]+shade[:,:,None]*[1,.74,.57]
    iris_tex=add_texture(g,'iris-radial.png',np.clip(col,7,178).astype('uint8'))
    height=1.1*ridges-2.0*crypts+.35*arc
    gy,gx=np.gradient(cv2.GaussianBlur(height.astype('f'),(0,0),.78))
    normal=unit(np.stack([-gx*.47,gy*.47,np.ones_like(gx)],axis=-1))
    ntex=add_texture(g,'iris-stroma-normal.png',np.rint((normal*.5+.5)*255).astype('uint8'))
    # Generate branching episcleral vessels in circumferential coordinates. V=0 is the limbus.
    sh,sw=640,1024;v,u=np.meshgrid(np.linspace(0,1,sh),np.linspace(0,1,sw),indexing='ij')
    angle=2*np.pi*u; periphery=smooth((v-.04)/.38)
    shade=4*np.cos(angle*2-v*3)+3.5*np.sin(angle*3+v*7)-11*np.exp(-(v/.062)**2)
    flesh=(.28+.72*abs(np.cos(angle))**2)*periphery
    tint=np.zeros((sh,sw),'f')
    for k in range(134):
        phase=rng.uniform(0,sw);begin=rng.uniform(.31,.80);stop=rng.uniform(.015,.27);points=[]
        swing=rng.uniform(2,19);bend=rng.uniform(-48,48);freq=rng.uniform(6,15)
        for s in np.linspace(0,1,35):
            points.append((phase+bend*s+swing*np.sin(freq*s+k*.32)*s,sh*(begin+(stop-begin)*s)))
        for shift in [-sw,0,sw]:
            seg=np.rint(np.asarray(points)+[shift,0]).astype('i')
            cv2.polylines(tint,[seg],False,float(rng.uniform(.28,.85)),1,cv2.LINE_AA)
        if k%3==0:
            branch=np.asarray(points[15:]);branch[:,0]+=np.linspace(0,rng.uniform(-13,13),len(branch))
            cv2.polylines(tint,[np.rint(branch).astype('i')],False,.34,1,cv2.LINE_AA)
    tint=cv2.GaussianBlur(tint,(0,0),.59)*np.clip(periphery+.22,0,1)
    scl=np.array([213,202,192.])+shade[:,:,None]+flesh[:,:,None]*[7,-6,-8]-tint[:,:,None]*[9,48,37]
    stex=add_texture(g,'sclera-episcleral.png',np.clip(scl,0,255).astype('uint8'))
    sclera=material(g,'Sclera · surface vessels and limbal transition',[.84,.86,.88,1],.52,stex)
    iris=material(g,'Iris · anterior stroma and crypts',[.90,.88,.88,1],.70,iris_tex)
    g.doc['materials'][iris]['normalTexture']={'index':ntex,'scale':.34}
    pupil=material(g,'Pupil · recessed light-absorbing cavity',[.0011,.00065,.00055,1],.91)
    cornea=material(g,'Cornea · optical shell',[1,1,1,1],.054,doubleSided=False)
    specular(g,iris,.08);specular(g,pupil,.022);specular(g,sclera,.26);specular(g,cornea,.76)
    for k in ['KHR_materials_ior','KHR_materials_transmission','KHR_materials_volume']:extension(g,k)
    g.doc['materials'][cornea]['extensions'].update(KHR_materials_ior={'ior':OPTICS['cornealIor']},KHR_materials_transmission={'transmissionFactor':1.},KHR_materials_volume={'thicknessFactor':OPTICS['cornealCentralThickness']})
    return sclera,iris,pupil,cornea


def ring_faces(rows,cols):
    ids=np.arange(rows*(cols+1)).reshape(rows,cols+1);a=ids[:-1,:-1].ravel();b=a+cols+1
    return np.vstack([np.c_[a,b,b+1],np.c_[a,b+1,a+1]])


def physical_apertures(p,f,morph,centers):
    """Ray sample the actual eyelid aperture. Every visible margin anchor retains its skin triangle."""
    import cv2
    from scipy.ndimage import gaussian_filter1d
    apertures={}
    for side,c in centers.items():
        dx=.000079;nx=390;ny=325
        x0=c[0]-nx*dx/2;y0=c[1]-ny*dx/2
        coords=(p[:,:2]-[x0,y0])/dx
        selected=(p[f,2].min(1)>.087)&(coords[f,0].max(1)>=0)&(coords[f,0].min(1)<nx)&(coords[f,1].max(1)>=0)&(coords[f,1].min(1)<ny)
        z=np.full((ny,nx),-.1,'f');index=np.full((ny,nx),-1,'i');bary=np.zeros((ny,nx,3),'f')
        for fi in np.flatnonzero(selected):
            tri=f[fi];vi=coords[tri];lo=np.maximum(vi.min(0).astype(int),0);hi=np.minimum(vi.max(0).astype(int)+2,[nx,ny])
            if np.any(hi<=lo):continue
            t0,t1=vi[0]-vi[2],vi[1]-vi[2];det=t0[0]*t1[1]-t0[1]*t1[0]
            if abs(det)<.00001:continue
            X,Y=np.meshgrid(np.arange(lo[0],hi[0])-vi[2,0],np.arange(lo[1],hi[1])-vi[2,1])
            w0=(X*t1[1]-Y*t1[0])/det;w1=(Y*t0[0]-X*t0[1])/det;w2=1-w0-w1
            dep=w0*p[tri[0],2]+w1*p[tri[1],2]+w2*p[tri[2],2];sl=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
            mask=(np.minimum(np.minimum(w0,w1),w2)>=-.00001)&(dep>z[sl]);z[sl][mask]=dep[mask];index[sl][mask]=fi;bary[sl][mask]=np.stack([w0,w1,w2],axis=-1)[mask]
        xx=(np.arange(nx)*dx+x0-c[0])[None,:];yy=(np.arange(ny)*dx+y0-c[1])[:,None];r2=xx*xx+yy*yy
        rx,ry,rz=OPTICS['globeHorizontalRadius'],OPTICS['globeVerticalRadius'],OPTICS['globeAxialRadius'];R=OPTICS['irisOuterRadius'];rc=OPTICS['anteriorCornealRadius']
        E=1-(xx/rx)**2-(yy/ry)**2;sclz=rz*np.sqrt(np.maximum(E,0));front=rz*np.sqrt(1-(R/((rx+ry)*.5))**2)-np.sqrt(rc**2-R**2)+np.sqrt(np.maximum(0,rc**2-r2))
        boundary=c[2]+np.where(r2<R*R,front,sclz)
        visible=((boundary>z+.000035)&(E>0)&(yy<.009)&(yy>-.009)).astype(np.uint8)
        _,labels,stats,_=cv2.connectedComponentsWithStats(visible); component=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]); vis=labels==component
        valid=np.flatnonzero(vis.sum(0)>4);xcols=np.rint(np.linspace(valid[0]+2,valid[-1]-2,61)).astype(int)
        rec=[]
        for upper in (True,False):
            yedge=np.array([np.flatnonzero(vis[:,i]).max() if upper else np.flatnonzero(vis[:,i]).min() for i in xcols],'f')
            yedge=gaussian_filter1d(yedge,1.30); points=[]; vi=[]; bw=[]
            for ix,iy in zip(xcols,yedge):
                # Bind to the first actual skin hit outside the optical opening, not the eye socket behind it.
                direction=1 if upper else -1
                samples=np.clip(np.rint(iy+direction*np.arange(1,23)).astype(int),0,ny-1)
                good=samples[(index[samples,ix]>=0)&(z[samples,ix] >= boundary[samples,ix]-.00018)]
                chosen=good[0] if len(good) else next((s for s in samples if index[s,ix]>=0),samples[-1])
                tri=f[max(0,index[chosen,ix])];weights=bary[chosen,ix]
                if weights.sum()<.5:weights=np.ones(3)/3
                pt=np.einsum('i,ij->j',weights,p[tri]);pt[0]=x0+ix*dx;pt[1]=y0+iy*dx
                points.append(pt);vi.append(tri);bw.append(weights)
            vi=np.asarray(vi);bw=np.asarray(bw)
            delta={k:np.einsum('ij,ijk->ik',bw,d[vi]) for k,d in morph.items()}
            path=np.asarray(points);path[:,2]=gaussian_filter1d(path[:,2],1.65)
            rec.append({'position':path,'morph':delta})
        apertures[side]=rec
    return apertures


def add_ocular(g,centers,obs,idx,skin,apertures):
    mats=eye_materials(g,obs);o=OPTICS; R=o['irisOuterRadius']; pupil=o['pupilRadiusAtRest']; kz=o['irisPlaneOffset'];rx,ry,rz=o['globeHorizontalRadius'],o['globeVerticalRadius'],o['globeAxialRadius']
    rc=o['anteriorCornealRadius'];ri=o['posteriorCornealRadius'];cols=144;angle=np.linspace(0,2*np.pi,cols+1)
    car=material(g,'Caruncle · hydrated nasal conjunctiva',[.44,.215,.19,1],.32);specular(g,car,.28)
    for side,center in centers.items():
        sign=1 if side=='Left' else -1
        lin=np.linspace(0,1,48);th,T=np.meshgrid(angle,lin)
        limbang=np.arcsin(R*np.sqrt((np.cos(th)/rx)**2+(np.sin(th)/ry)**2))
        polar=limbang+(np.pi-.0002-limbang)*T
        # An eccentric cross section still meets the circular limbus exactly.
        axial=1/np.sqrt((np.cos(th)/rx)**2+(np.sin(th)/ry)**2)
        rad=np.sin(polar)*axial
        limbus0=rz*math.sqrt(1-(R/((rx+ry)*.5))**2)
        zglobe=rz*np.cos(polar)+(limbus0-rz*np.cos(limbang))*np.exp(-(T/.095)**2)
        xyz=np.stack([rad*np.cos(th),rad*np.sin(th),zglobe],-1)+center
        u=np.stack([(th/(2*np.pi)+(0 if sign>0 else .5))%1,np.sqrt(T)],-1);u[:,-1,0]=1 if sign>0 else .5
        p=xyz.reshape(-1,3)
        upper,lower=(obj['position'] for obj in apertures[side]);xx=p[:,0];dy=p[:,1]
        high=np.interp(xx,upper[:,0],upper[:,1]);low=np.interp(xx,lower[:,0],lower[:,1])
        top_shadow=.39*np.exp(-np.maximum(0,high-dy)/.00255);lower_shadow=.15*np.exp(-np.maximum(0,dy-low)/.00155)
        shade=np.clip(1-top_shadow-lower_shadow,.46,1)
        scl_color=np.stack([shade,shade*.988,shade*.982],-1)
        surface(g,'DH_Sclera_'+side,p,ring_faces(len(lin),cols),u.reshape(-1,2),mats[0],gaze_deltas(p,center,side),colors=scl_color)
        # Recessed iris annulus. The pupil is a true geometric opening. A separate concave
        # absorbing surface sits behind it, so an oblique camera sees parallax at the margin.
        radii=np.linspace(pupil,R,26);th,r=np.meshgrid(angle,radii); phase=(r-pupil)/(R-pupil)
        crypt=.00011*np.sin(th*17+.7*np.sin(th*5))*np.exp(-((phase-.29)/.25)**2)
        h=kz+.00034*(1-phase)**2+.00015*np.exp(-((phase-.32)/.13)**2)+crypt-.00090*smooth((r/R-.76)/.24)
        p=np.stack([r*np.cos(th),r*np.sin(th),h],-1).reshape(-1,3)+center
        uv=np.stack([.5+.5*r*np.cos(th)/R,.5-.5*r*np.sin(th)/R],-1).reshape(-1,2)
        motion=gaze_deltas(p,center,side);dr=o['pupilRadiusRangePerUnit']*(1-phase)**1.4
        motion['pupilDilate'+side]=np.stack([dr*np.cos(th),dr*np.sin(th),-.00011*(1-phase)],-1).reshape(-1,3)
        surface(g,'DH_Iris_'+side,p,ring_faces(len(radii),cols),uv,mats[1],motion)
        radii=np.linspace(.000004,pupil*1.48,13);th,r=np.meshgrid(angle,radii)
        posterior=kz-.0021+.00064*(r/(pupil*1.48))**2
        p=np.stack([r*np.cos(th),r*np.sin(th),posterior],-1).reshape(-1,3)+center;uv=np.stack([.5+.48*r*np.cos(th)/(pupil*1.48),.5-.48*r*np.sin(th)/(pupil*1.48)],-1).reshape(-1,2)
        motion=gaze_deltas(p,center,side);motion['pupilDilate'+side]=np.stack([r*np.cos(th)*.45,r*np.sin(th)*.45,r*0],-1).reshape(-1,3)
        surface(g,'DH_Pupil_'+side,p,ring_faces(len(radii),cols),uv,mats[2],motion)
        # Anatomical anterior and posterior optical surfaces with opposite winding and a sealed limbus.
        radii=np.linspace(.000002,R,26);th,r=np.meshgrid(angle,radii)
        limbus_z=limbus0
        sag=np.sqrt(rc**2-r*r)-math.sqrt(rc**2-R**2);front=limbus_z+sag
        rear_center=limbus_z+rc-math.sqrt(rc**2-R**2)-o['cornealCentralThickness']
        rear=rear_center-(ri-np.sqrt(ri**2-r*r))
        frontp=np.stack([r*np.cos(th),r*np.sin(th),front],-1).reshape(-1,3)+center
        backp=np.stack([r*np.cos(th),r*np.sin(th),rear],-1).reshape(-1,3)+center
        cf=ring_faces(len(radii),cols);offset=len(frontp);edge=(len(radii)-1)*(cols+1)+np.arange(cols)
        bridge=np.vstack([np.c_[edge,edge+1,edge+offset],np.c_[edge+1,edge+offset+1,edge+offset]])
        p=np.vstack([frontp,backp]);uv=np.tile(np.stack([.5+.5*r*np.cos(th)/R,.5-.5*r*np.sin(th)/R],-1).reshape(-1,2),(2,1))
        surface(g,'DH_Cornea_'+side,p,np.vstack([cf,cf[:,::-1]+offset,bridge]),uv,mats[3],gaze_deltas(p,center,side))
        nasal=0 if sign>0 else -1
        xs=np.linspace(upper[nasal,0],upper[nasal,0]+sign*.00175,13)
        ht=np.interp(xs,upper[:,0],upper[:,1]);lt=np.interp(xs,lower[:,0],lower[:,1])
        mid=(ht+lt)*.5;rad=np.minimum(abs(ht-lt)*.33,.00064)*np.sin(np.linspace(0,np.pi,13))**.65
        pp=[];uv=[];hc=[]
        for j,(xj,cj,rj) in enumerate(zip(xs,mid,rad)):
            for k,v in enumerate(np.linspace(-1,1,7)):
                yj=cj+v*rj;front=center[2]+rz*np.sqrt(max(0,1-((xj-center[0])/rx)**2-((yj-center[1])/ry)**2))
                pp.append([xj,yj,front+.00005+(.00020*(1-v*v))*np.sin(j*np.pi/12)]);uv.append([j/12,k/6]);hc.append([0,-v*rj*.85,-.0023])
        ff=ring_faces(13,6)
        if sign>0:ff=ff[:,::-1]
        surface(g,'DH_LacrimalCaruncle_'+side,np.asarray(pp),ff,uv,car,{'eyeBlink'+side:np.asarray(hc)})
    front_apex=limbus0+rc-math.sqrt(rc**2-R**2);back_apex=front_apex-o['cornealCentralThickness']
    stats={'axis':[0,0,1],'corneaFrontCenter':[0,0,front_apex-rc],'corneaFrontRadius':rc,'corneaBackCenter':[0,0,back_apex-ri],'corneaBackRadius':ri,'corneaFrontApexZ':front_apex,'corneaBackApexZ':back_apex,'anteriorChamberDepth':back_apex-kz,'irisPlaneZ':kz,'irisRadius':R,'pupilRadius':pupil,'pupilRadiusDelta':o['pupilRadiusRangePerUnit'],'corneaIor':o['cornealIor'],'aqueousIor':o['aqueousIor'],'pupilMorphRange':[-.6,1]}
    return {side:{**stats,'irisPeripheralSag':.00090,'irisSagStartFraction':.76,'center':c.tolist(),'upperLidProfile':(apertures[side][0]['position'][::3,:2]-c[:2]).round(7).tolist(),'lowerLidProfile':(apertures[side][1]['position'][::3,:2]-c[:2]).round(7).tolist(),'meshNames':{'sclera':'DH_Sclera_'+side,'iris':'DH_Iris_'+side,'pupil':'DH_Pupil_'+side,'cornea':'DH_Cornea_'+side,'caruncle':'DH_LacrimalCaruncle_'+side}} for side,c in centers.items()}


def eyelid_uv_patches(g,attrs,faces,morph,markers):
    """Give the rolled upper lid its own metric UV in extension, on the actual moving skin triangles."""
    from PIL import Image
    import cv2
    from scipy.ndimage import gaussian_filter1d
    pic=np.array(Image.open(ROOT/'reference/detail/front-closed.png').convert('RGB'))
    lm=read_points(CACHE/'detail-closed-landmarks.json');pts=attrs['POSITION']
    # Crop both eyes in one texture. Stored coordinates are defined by the tracked reference, so
    # rotating the head or looking from the side does not flatten the movement.
    shadow=lm[[*LIDS[0],*LIDS[2]]]
    x0=int(shadow[:,0].min()-55);x1=int(shadow[:,0].max()+55)
    y0=int(shadow[:,1].min()-100);y1=int(shadow[:,1].max()+55)
    patch=pic[y0:y1,x0:x1].copy()
    tex=add_texture(g,'lid-surface-closed.png',patch)
    material_id=material(g,'Upper palpebral skin · extended-pose metric UV',[1,1,1,1],.53,tex,alphaMode='BLEND',doubleSided=False)
    specular(g,material_id,.32)
    gray=cv2.cvtColor(pic,cv2.COLOR_RGB2GRAY).astype('f');regions=[]
    for j,side in [(0,'Right'),(2,'Left')]:
        blink='eyeBlink'+side; closed=pts+morph[blink]; u=markers[LIDS[j]];l=markers[LIDS[j+1]]; centerline=(closed[u]+closed[l])*.5
        ref=(lm[LIDS[j]]+lm[LIDS[j+1]])*.5; order=np.argsort(centerline[:,0]);centerline=centerline[order];ref=ref[order]
        low,high=centerline[[0,-1],0];sx=(ref[-1,0]-ref[0,0])/(high-low)
        # Fit a smooth lash contact curve to the pixels and to the physical lid landmarks.
        columns=np.arange(int(ref[:,0].min()-30),int(ref[:,0].max()+30))
        ybase=np.interp(columns,ref[:,0],ref[:,1]); off=np.arange(-9,9)
        coords=np.clip(np.rint(ybase[:,None]+off).astype(int),0,gray.shape[0]-1)
        line=gaussian_filter1d(ybase+off[np.argmin(gray[coords,columns[:,None]],axis=1)],4.8)
        x=closed[:,0];s=(x-low)/(high-low);seam=np.interp(x,centerline[:,0],centerline[:,1]);height=closed[:,1]-seam
        xref=ref[0,0]+(x-low)*sx
        # Stop before the photographed eyelashes. Actual lash tubes provide their own silhouette.
        yref=np.interp(xref,columns,line)-np.maximum(height,-.00045)*sx-2.7
        uv=np.c_[(xref-x0)/(x1-x0),(yref-y0)/(y1-y0)]
        weights=smooth((s+.12)/.14)*smooth((1.12-s)/.14)*smooth((height+.0005)/.00090)*smooth((.018-height)/.0045)
        weights*=smooth((np.linalg.norm(morph[blink],axis=1)-.00020)/.0018)
        cn=normals(closed,faces);weights*=smooth((closed[:,2]-.106)/.013)*smooth((cn[:,2]+.17)/.66)
        sel=(weights[faces].mean(1)>.014)&(cn[faces,2].mean(1)>-.03);chosen, remap=np.unique(faces[sel],return_inverse=True)
        local_faces=remap.reshape(-1,3);lift=np.zeros((len(chosen),3),'f')
        # The epidermal patch shares the canonical skin geometry and named morphs. Offset 60 μm
        # prevents coplanar depth fighting, and its outer boundary fades back into the main atlas.
        lift[:,2]=.000075;pp=pts[chosen]+lift;uv=uv[chosen].clip(0,1)
        col=np.ones((len(chosen),4),'f');col[:,3]=weights[chosen]
        sm={k:dv[chosen] for k,dv in morph.items() if np.max(abs(dv[chosen]))>.0000035}
        mi=surface(g,'DH_UpperLidSkin_'+side,pp,local_faces,uv,material_id,sm,colors=col)
        prim=g.doc['meshes'][mi]['primitives'][0];prim['attributes']['_DH_SKIN_INDEX']=g.add(chosen,5123,34962)
        prim['attributes']['NORMAL']=g.add(attrs['NORMAL'][chosen],target=34962)
        for key,tr in zip(sm,prim['targets']):
            tr['NORMAL']=g.add(normals(pts+morph[key],faces)[chosen]-attrs['NORMAL'][chosen],sparse=True)
        regions.append({'mesh':'DH_UpperLidSkin_'+side,'vertices':len(chosen),'masterVertexAttribute':'_DH_SKIN_INDEX','exposedPose':'eyeBlink'+side})
    return regions


def hair_and_scalp(g,target,obs):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions,vision
    from PIL import Image
    from scipy.ndimage import distance_transform_edt,gaussian_filter1d
    from scipy.spatial import cKDTree
    im=np.array(Image.open(ROOT/'reference/model.png').convert('RGB')); h,w=im.shape[:2]
    path=CACHE/'detail-hair-mask.npy'
    if path.exists():mask=np.load(path)
    else:
        opts=vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(CACHE/'portrait-segmenter.tflite')),output_confidence_masks=True)
        with vision.ImageSegmenter.create_from_options(opts) as m:
            result=m.segment(mp.Image(image_format=mp.ImageFormat.SRGB,data=im))
            if len(result.confidence_masks)<6:raise ValueError('Multiclass hair segmentation is required')
            mask=result.confidence_masks[1].numpy_view().copy();np.save(path,mask)
    mask=np.asarray(mask).squeeze()
    if mask.shape!=(h,w):mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_LINEAR)
    hair=mask>.48
    _,idx=distance_transform_edt(~hair,return_indices=True); extended=im[idx[0],idx[1]]
    # Derive horizontal frontal contours from the observed hair segmentation. The shell sweeps
    # these constraints around a round skull, with independent anterior and posterior depth.
    xmid=obs[[468,473],0].mean(); yyhair,xxhair=np.where(hair)
    top=float(np.quantile(yyhair,.0001));bottom=float(np.quantile(yyhair,.9978)); rows=np.arange(h)
    outlines=[]
    for sign in (-1,1):
        inner=[];outer=[]
        for y in rows:
            col=(np.flatnonzero(hair[y])-xmid)*sign;col=col[col>=0]
            inner.append(np.quantile(col,.009) if len(col)>3 else np.nan)
            outer.append(np.quantile(col,.992) if len(col)>3 else np.nan)
        def fill(values):
            v=np.asarray(values);ok=np.isfinite(v);return gaussian_filter1d(np.interp(rows,rows[ok],v[ok]),4)
        inside=fill(inner);outside=fill(outer)
        # Above the frontal hairline the nested shell has one continuous crown, including both UV seam vertices.
        center_covered=gaussian_filter1d(mask[:,int(xmid)].astype('f'),2)
        inside*=1-smooth((center_covered-.22)/.64);inside=np.maximum(0,inside-3)
        outlines.append((inside,outside))
    M=np.linalg.lstsq(np.c_[obs[:468],np.ones(468)],target,rcond=None)[0]
    _,skin,_,_=primitive(g,0);ps=skin['POSITION'];ns=skin['NORMAL']
    scalp=ps[(ps[:,1]>1.273)&(ps[:,2]>.015)&(ns[:,2]>-.12)]; tree=cKDTree(scalp[:,:2])
    def sweep(u,v,geometry=True):
        u,v=np.broadcast_arrays(np.asarray(u),np.asarray(v))
        wave=(.008*np.cos(29*u+1.0)+.005*np.sin(95*u))*(smooth((v-.79)/.21))
        y=top+(bottom-top)*(v+wave);yi=np.clip(y.astype(int),0,h-1)
        si,so=outlines[0][0][yi],outlines[0][1][yi];di,do=outlines[1][0][yi],outlines[1][1][yi]
        left=np.arcsin(np.clip(si/np.maximum(so,2),0,.987));right=np.arcsin(np.clip(di/np.maximum(do,2),0,.987))
        theta=right+(2*np.pi-right-left)*u;sin=np.sin(theta);cos=np.cos(theta)
        xp=xmid+np.where(sin>=0,do,so)*sin
        flat=np.stack([xp,y,np.ones_like(xp)],axis=-1)@M;level=flat[...,1]
        depth_front=np.interp(level,[1.22,1.28,1.34,1.40,1.45,1.48,1.50,1.52],[.092,.102,.125,.147,.149,.132,.102,.059])
        center=np.interp(level,[1.24,1.33,1.43,1.52],[.012,.018,.024,.032])
        rz=np.where(cos>=0,depth_front-center,.096)
        cap=np.clip((so+do)/400,.02,1)**.62
        z=center+np.sign(cos)*rz*abs(cos)**.78*cap
        drift=(.0014*np.sin(u*76+v*8)+.00065*np.sin(u*143-v*13))*smooth(np.minimum(u,1-u)/.055)
        z+=cos*drift*smooth(v/.16);flat[...,0]+=sin*drift*smooth(v/.16)
        if geometry:
            near_edge=(1-smooth(np.minimum(u,1-u)/.078))*smooth((np.maximum(di,si)-8)/34)*smooth((level-1.342)/.059)
            sel=near_edge>.001
            if np.any(sel):
                sdist,ids=tree.query(flat[sel],k=12)
                surf=np.max(scalp[ids,2]-sdist*.15,axis=1)
                close=near_edge[sel]*smooth((.017-sdist[:,0])/.012)
                z[sel]=z[sel]*(1-close)+(surf+.0011)*close
        return np.concatenate([flat,z[...,None]],axis=-1),xp,y,theta
    nv,nu=97,181;U,V=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv))
    p,xp,yp,theta=sweep(U,V);f=[]
    for j in range(nv-1):
        for i in range(nu-1):
            k=j*nu+i;f.extend([(k,k+nu+1,k+nu),(k,k+1,k+nu+1)])
    f=np.asarray(f)[:,::-1]
    # Evaluate an atlas in material coordinates. Back and far side receive continuous narrow
    # fibers, while frontal pixels retain the real person's parting and colored strands.
    texh,texw=880,1500;uu,vv=np.meshgrid(np.linspace(0,1,texw),np.linspace(0,1,texh))
    _,sx,sy,tt=sweep(uu,vv,False);sample=cv2.remap(extended,sx.astype('f'),sy.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
    rng=np.random.default_rng(52);grid=np.linspace(0,1,4096);grain=rng.normal(0,1,len(grid))
    strand=uu+.010*np.sin(vv*10+uu*11)+.004*np.sin(vv*23-uu*31)
    short=np.interp(strand%1,grid,grain);long=np.sin(strand*2433)+np.sin(strand*839)
    back=np.array([31,25,28])[None,None,:]+(3*short+2.2*long+9*np.maximum(0,np.cos(tt*3.1+vv*2.4))**9)[:,:,None]*[1,.89,.90]
    blend=smooth((np.cos(tt)+.26)/.75);atlas=sample*blend[:,:,None]+back*(1-blend[:,:,None])
    sample_alpha=cv2.remap(mask,sx.astype('f'),sy.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    edge=1-smooth(np.minimum(uu,1-uu)/.014)
    cover=1-edge*(1-smooth((sample_alpha-.055)/.70))
    atlas=np.dstack([np.clip(atlas*.86,3,149).astype('uint8'),np.rint(cover*255).astype('uint8')])
    tx=add_texture(g,'hair-observed-front.png',atlas)
    mat=material(g,'Hair · volumetric bob and portrait strands',[.89,.86,.87,1],.72,tx,doubleSided=True,alphaMode='MASK',alphaCutoff=.27);specular(g,mat,.095)
    nm=unit(np.stack([.19*np.cos(strand*2630)+.075*np.cos(strand*6760),.04*np.sin(vv*76+uu*33),np.ones_like(vv)],axis=-1))
    nt=add_texture(g,'hair-fiber-normal.png',np.rint((nm*.5+.5)*255).astype('uint8'));g.doc['materials'][mat]['normalTexture']={'index':nt,'scale':.27}
    # Replace the old laminated stock haircut completely, preserving head attachment.
    d=g.doc;d['nodes'][0]['children']=[n for n in d['nodes'][0]['children'] if d['nodes'][n].get('mesh') not in (5,6)]
    uv_shell=np.stack([U,V],-1).reshape(-1,2);fp=p.reshape(-1,3).copy()
    seam=np.linalg.norm(p[:,0]-p[:,-1],axis=1)<.0011
    for j in np.where(seam)[0]:fp[j*nu]=fp[(j+1)*nu-1]=(fp[j*nu]+fp[(j+1)*nu-1])*.5
    pole=len(fp);fp=np.vstack([fp,p[0].mean(0)+[0,.001,0]])
    uv_shell=np.vstack([uv_shell,[.5,0]])
    f=np.vstack([f,[[pole,i+1,i] for i in range(nu-1)]])
    mindex=surface(g,'DH_Coiffure',fp,f,uv_shell,mat)
    gn=normals(fp,f)
    for j in np.where(seam)[0]:
        i=j*nu;k=(j+1)*nu-1;gn[i]=gn[k]=unit(gn[i]+gn[k])
    d['meshes'][mindex]['primitives'][0]['attributes']['NORMAL']=g.add(gn,target=34962)
    # Inside return surfaces close the temples and ends. They read as hair volume in oblique views.
    inner=p.copy();inner[:,:,0]*=.94;inner[:,:,2]=.021+(inner[:,:,2]-.021)*.85;inner[:,:,1]+=.0012
    bands=[];fac=[];uvb=[]
    for line0,line1 in [(p[:,0],inner[:,0]),(p[:,-1],inner[:,-1]),(p[-1],inner[-1])]:
        start=len(bands)
        for j,(a,b) in enumerate(zip(line0,line1)):
            bands.extend([a,b]);uvb.extend([[j/(len(line0)-1),0],[j/(len(line0)-1),1]])
            if j:
                k=start+2*j;fac.extend([[k-2,k-1,k],[k-1,k+1,k]])
    hair_inner=material(g,'Hair · shadowed underlayers',[.020,.012,.014,1],.86,doubleSided=True);specular(g,hair_inner,.11)
    surface(g,'DH_HairInnerMargins',bands,fac,uvb,hair_inner)
    pos=[];fac=[];uv=[];rng=np.random.default_rng(93)
    for s in (0,1):
        for _ in range(320):
            u0=rng.uniform(.003,.245);start=rng.uniform(.009,.48);end=min(1,start+rng.uniform(.27,.80))
            bend=rng.uniform(.004,.024);phase=rng.uniform(0,2*np.pi);width=rng.uniform(.000027,.000066)
            t=np.linspace(0,1,18);us=u0+bend*np.sin(t*4+phase);us=np.clip(us,0,.43)
            if s:us=1-us
            xyz,_,_,th=sweep(us,start+(end-start)*t);off=rng.uniform(.00006,.0016)*np.sin(np.pi*t)**.75
            xyz[:,0]+=np.sin(th)*off;xyz[:,2]+=np.cos(th)*off;w=width*(1-t*.84)
            k0=len(pos)
            for j,c in enumerate(xyz):
                pos.extend([c+[-w[j],0,0],c+[w[j],0,0]]);uv.extend([[0,t[j]],[1,t[j]]])
                if j:
                    k=k0+2*j;fac.extend([[k-2,k-1,k],[k-1,k+1,k]])
    fm=material(g,'Hair · fine tapered filaments',[.0155,.0105,.011,1],.69,doubleSided=True);specular(g,fm,.15)
    surface(g,'DH_TempleFilaments',pos,fac,uv,fm)
    return len(f)


def eyes_fit(morph,p,centers):
    stats={}
    for side,c in centers.items():
        key='eyeBlink'+side;delta=morph[key];moving=(np.linalg.norm(delta,axis=1)>.00022)&(abs(p[:,0]-c[0])<.016)&(p[:,2]>c[2]+.0060)&(p[:,1]>c[1]-.013)&(p[:,1]<c[1]+.020)
        extra=np.zeros(len(p))
        for t in (.3,.55,.8,1.):
            v=p+delta*t;ellipse=1-((v[:,0]-c[0])/.01325)**2-((v[:,1]-c[1])/.01165)**2
            z=c[2]+.01210*np.sqrt(np.maximum(ellipse,0))+.00047
            extra=np.maximum(extra,np.where(moving&(ellipse>0),(z-v[:,2])/t,0))
        delta[:,2]+=np.minimum(extra,.0045)
        stats[side]={'sourceAffectedVertices':int(moving.sum()),'largestLidArcCorrectionMm':float(1000*np.clip(extra,0,.0045).max())}
    return stats


def landmarks_on_skin(p,n,src,target,est,morph):
    from scipy.spatial import cKDTree
    markers=src+.90*(target-src); visible=np.flatnonzero((p[:,2]>.052)&(p[:,1]>1.29)&(n[:,2]>-.32))
    tree=cKDTree(p[visible,:2]);ds,ii=tree.query(markers,k=112);ids=visible[ii]
    penalty=np.abs(p[ids,2]-est[:,None,2])*.15
    for j,ring in enumerate(LIPS):
        for landmark in ring[1:-1]:
            dy=morph['jawOpen'][ids[landmark],1]
            penalty[landmark]+=2.7*(np.maximum(0,-.006-dy) if j==0 else np.maximum(0,dy+.015))
    for j,ring in enumerate(LIDS):
        name='eyeBlink'+('Right' if j<2 else 'Left')
        for landmark in ring[1:-1]:
            dy=morph[name][ids[landmark],1]
            penalty[landmark]+=(np.maximum(0,dy+.0028) if j%2==0 else np.maximum(0,-dy-.00085))
    return ids[np.arange(len(markers)),(ds+penalty).argmin(1)]


def calibrate_lid_contact(p,morph,idx):
    for side,ul in [('Left',2),('Right',0)]:
        u=idx[LIDS[ul]][1:-1];l=idx[LIDS[ul+1]][1:-1];d=morph['eyeBlink'+side]
        gap=p[u,1]-p[l,1]; travel=d[l,1]-d[u,1]; factor=np.clip(gap/np.maximum(travel,.00015),.56,1.15)
        x=(p[u,0]+p[l,0])*.5;order=np.argsort(x)
        factor=np.interp(p[:,0],x[order],factor[order]);d*=factor[:,None]


def natural_lashes(g,apertures):
    from scipy.interpolate import PchipInterpolator
    near=material(g,'Lashes · tapered keratin',[.025,.014,.014,1],.65,doubleSided=True);specular(g,near,.12)
    rng=np.random.default_rng(410);stats={}
    for side,upper in [('Right',True),('Right',False),('Left',True),('Left',False)]:
        record=apertures[side][0 if upper else 1];pos=record['position'];t=np.linspace(0,1,len(pos))
        shape=PchipInterpolator(t,pos);action={k:PchipInterpolator(t,d) for k,d in record['morph'].items() if abs(d).max()>.00004}
        blink='eyeBlink'+side;out=[];deltas={k:[] for k in action};uv=[];f=[]
        count=84 if upper else 41
        for li,u in enumerate(np.linspace(.026,.968,count)+rng.uniform(-.0038,.0038,count)):
            outer=(1-u) if side=='Right' else u
            length=(.0031+.00215*outer+.0017*np.sin(np.pi*u))*rng.uniform(.78,1.13)*(1 if upper else .47)
            thick=rng.uniform(.000060,.000092)*(1 if upper else .63)
            origin=shape(u).copy();origin[2]+=.00016
            origin[1]+=(1 if upper else -1)*(.00012+.00018*(li%2));origin[2]+=.00010*(li%2)
            ang=(u-.50)*1.64+rng.uniform(-.24,.24)
            base=len(out)
            for j,s in enumerate(np.linspace(0,1,7)):
                dz=length*(.93*s-.29*s*s);dy=length*(.08*s+.66*s*s)*(1 if upper else -1)
                v=origin+[length*np.sin(ang)*s*.72,dy,dz]
                for k,phase in enumerate([0,2*np.pi/3,4*np.pi/3]):
                    rad=thick*(1-.94*s)
                    out.append(v+[rad*np.cos(phase),rad*np.sin(phase),0]);uv.append([k/2,s])
                    for name,fn in action.items():
                        dv=fn(u).copy()
                        if name==blink and upper:dv+=np.array([0,-(dy+length*.37*s*s),length*.06*s])
                        deltas[name].append(dv)
                if j:
                    a=base+(j-1)*3;b=base+j*3
                    for k in range(3):nxt=(k+1)%3;f.extend([[a+k,b+k,b+nxt],[a+k,b+nxt,a+nxt]])
        name='DH_Lashes_'+('Upper_' if upper else 'Lower_')+side;surface(g,name,out,f,uv,near,deltas);stats[name]=count
    return stats


def add_wetlines(g,apertures):
    from scipy.interpolate import PchipInterpolator
    mat=material(g,'Lacrimal margin · moist tissue',[.39,.205,.17,.57],.30,alphaMode='BLEND',doubleSided=True);specular(g,mat,.31);reports={}
    for side,upper in [('Left',True),('Left',False),('Right',True),('Right',False)]:
        record=apertures[side][0 if upper else 1];control=record['position']
        t=np.linspace(0,1,len(control));fine=np.linspace(0,1,47); path=PchipInterpolator(t,control)(fine)
        # A narrow rounded ribbon gives the exposed palpebral edge real depth.
        taper=np.sin(np.pi*fine)**.65; verts=[];uv=[]
        for j,(point,width) in enumerate(zip(path,taper)):
            for k,theta in enumerate(np.linspace(-.5,1.5,4)*np.pi):
                verts.append(point+[0,(1 if upper else -1)*(.000025+.000103*np.cos(theta))*width,(.000035+.000073*np.sin(theta))*width]);uv.append([fine[j],k/3])
        faces=[]
        for j in range(46):
            for k in range(3):
                i=j*4+k;faces.extend([[i,i+1,i+4],[i+1,i+5,i+4]])
        mm={key:np.repeat(PchipInterpolator(t,d)(fine),4,axis=0) for key,d in record['morph'].items() if np.max(np.abs(d))>.00002}
        name='DH_Margin_'+('Upper_' if upper else 'Lower_')+side;surface(g,name,verts,faces,uv,mat,mm)
        reports[name]={'curveVertices':47,'approxThicknessMm':.206}
    return reports


def oral_parts(g):
    for mi,name,matname,rough in [(3,'DH_Dentition','Enamel and gingiva',.32),(4,'DH_Tongue','Tongue · oral mucosa',.39)]:
        pr,a,f,m=primitive(g,mi);p=a['POSITION']; d=g.doc;d['materials'][mi]['name']=matname;d['materials'][mi]['pbrMetallicRoughness']['roughnessFactor']=rough
        if mi==4:
            front=smooth((p[:,2]-.087)/.032);tip=front*smooth((.019-abs(p[:,0]))/.012)
            for key,delta in [('tongueTipUp',np.c_[np.zeros(len(p)),.0076*tip,-.002*tip]),('tongueProtrude',np.c_[np.zeros(len(p)),-.0028*front,.0105*front])]:
                if key not in m:d['meshes'][mi]['extras']['targetNames'].append(key);d['meshes'][mi]['weights'].append(0);m[key]=delta
            a,f,m=refine(a,f,m)
        replace_primitive(g,mi,a,f,m,name)
    center=np.array([0,1.343,.079]);p,f,uv=circular_patch(center,.022,.017,.021,np.pi-.001,22,64)
    # Upper/posterior oral cavity closes the view past the dental arch on open-jaw shots.
    keep=f[(p[f,2].mean(1)<.091)];dy=-.012*smooth((1.355-p[:,1])/.029)
    mm={'jawOpen':np.c_[p[:,0]*0,dy,-.002*smooth((1.355-p[:,1])/.029)]}
    surface(g,'DH_OralVault',p,keep[:,::-1],uv,material(g,'Oral vault · dark mucosa',[.072,.012,.018,1],.48,doubleSided=True),mm)


def geom_report(p,d,markers):
    report={}
    for lr,(u,l),s in [('Right',(0,1),'eyeBlinkRight'),('Left',(2,3),'eyeBlinkLeft')]:
        ui=markers[LIDS[u]][1:-1];li=markers[LIDS[l]][1:-1]
        # Corresponding sparse landmarks measure the vertical gap, signed so overlap stays visible.
        measures={}
        for frame in (0,.5,1.):
            v=p+d[s]*frame;gap=(v[ui,1]-v[li,1])*1000
            measures[str(frame)]={'medianSignedGapMm':round(float(np.median(gap)),3),'meanAbsGapMm':round(float(abs(gap).mean()),3),'largestOverlapMm':round(float(max(0,-min(gap))),3)}
        report[lr]=measures
    return report


def build(skip_scene=False):
    import time
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    g=Gltf(ROOT/'assets/reference-actor.glb'); d=g.doc
    src,target,obs,genpoints,est=references()
    pr,base,tri,orig_morph=primitive(g,0);original=base['POSITION'].copy();original_count=len(original)
    a={k:v.copy() for k,v in base.items()};f=tri.copy()
    p=face_warp(original,src,target);a['POSITION']=p
    morph={key:(face_warp(original+v,src,target)-p).astype('f') if np.max(abs(v))>0 else v for key,v in orig_morph.items()}
    centers={}
    for side,sign in [('Right',-1),('Left',1)]:
        rest=np.array([[.027*sign,1.40810,.11412]],'f');centers[side]=face_warp(rest,src,target)[0]
    for step in range(2): a,f,morph=refine(a,f,morph)
    p=a['POSITION'];a['NORMAL']=normals(p,f)
    idx=landmarks_on_skin(p,a['NORMAL'],src,target,est,morph)
    calibrate_lid_contact(p,morph,idx);stats=eyes_fit(morph,p,centers)
    channels=json.loads((ROOT/'assets/rig.json').read_text())['face']
    tmp=OUT/'graph-source.writing.npz'
    np.savez_compressed(tmp,vertices=p,triangles=f.astype('int32'),morphs=np.stack([morph[k] for k in channels]),landmark_indices=idx.astype('int32'),morph_names=np.array(channels))
    tmp.replace(OUT/'graph-source.npz')
    print('GRAPH READY',len(p),len(f),round(time.perf_counter()-start,1),flush=True)
    replace_primitive(g,0,a,f,morph,'DH_Skin')
    # The original eyes and lash atlas contained baked catchlights. The new iris, aperture and cornea are independent geometry.
    d['nodes'][0]['children']=[n for n in d['nodes'][0]['children'] if d['nodes'][n].get('mesh') not in (1,2)]
    apertures=physical_apertures(p,f,morph,centers)
    optics=add_ocular(g,centers,obs,idx,p,apertures)
    # Refit the lash strip and underlying mouth hardware to the same neutral identity warp as the skin.
    lash_counts=natural_lashes(g,apertures)
    lids=add_wetlines(g,apertures)
    oral_parts(g)
    for mi in (3,4):
        oldpr,aa,ff,mm=primitive(g,mi);oldp=aa['POSITION'];aa['POSITION']=face_warp(oldp,src,target)
        for k,v in mm.items():mm[k]=face_warp(oldp+v,src,target)-aa['POSITION']
        replace_primitive(g,mi,aa,ff,mm,d['meshes'][mi]['name'])
    print('FACE COMPONENTS READY',round(time.perf_counter()-start,1),flush=True)
    total=uv_reproject(g,base,tri,src,obs,genpoints,a,f,morph,idx);microrelief(g)
    patches=eyelid_uv_patches(g,a,f,morph,idx)
    print('SKIN PBR READY',total,round(time.perf_counter()-start,1),flush=True)
    hairfaces=hair_and_scalp(g,target,obs)
    d['materials'][7]['name']='Wardrobe · navy suit';d['materials'][8]['name']='Footwear · leather'
    for i in [7,8]:d['meshes'][i]['name']='DH_'+('Suit' if i==7 else 'Shoes')
    tmp_model=MODEL.with_suffix('.writing.glb');g.write(tmp_model);tmp_model.replace(MODEL)
    used=[n.get('mesh') for i,n in enumerate(d['nodes']) if 'mesh'in n and any(i in nn.get('children',[]) for nn in d['nodes'])]
    meshinfo={};allpos=[]
    for mi in used:
        m=d['meshes'][mi];counts=[];tris=0;meshpos=[]
        for pr in m['primitives']:
            ix=g.array(pr['indices']).ravel();mp=g.array(pr['attributes']['POSITION']);meshpos.append(mp[np.unique(ix)])
            counts.append(len(mp));tris+=len(ix)//3
        mp=np.vstack(meshpos);allpos.append(mp)
        meshinfo[m['name']]={'vertices':max(counts),'triangles':tris,'morphTargets':len(m.get('extras',{}).get('targetNames',[])),'min':mp.min(0).round(6).tolist(),'max':mp.max(0).round(6).tolist()}
    allpos=np.vstack(allpos)
    def pt(v):return np.asarray(v).round(6).tolist()
    eye=(centers['Right']+centers['Left'])/2;mouth=p[idx[[13,14]]].mean(0)
    targets={'head':pt([0,1.394,.094]),'eyes':pt(eye+[0,0,.011]),'leftEye':pt(centers['Left']+[0,0,.011]),'rightEye':pt(centers['Right']+[0,0,.011]),'mouth':pt(mouth),'bust':pt([0,1.312,.073])}
    meta={'coordinateSystem':'glTF right-handed Y-up, front +Z, subject left at +X','metersPerUnit':1,'units':'m','skinMesh':'DH_Skin','graphSource':'/assets/detail/graph-source.npz','asset':'/assets/detailed-actor.glb','editableAsset':'/assets/detailed-actor.blend','bounds':{'min':pt(allpos.min(0)),'max':pt(allpos.max(0))},'targets':targets,'meshes':meshinfo,'vertexCounts':{k:v['vertices'] for k,v in meshinfo.items()},'materialNames':[m.get('name','Source legacy') for m in d['materials']],'textures':['/assets/detail/'+v.name for v in sorted(OUT.iterdir()) if v.suffix.lower() in ('.jpg','.png')],'loading':'Use GLTFLoader. Apply rig.json named morphs on every mesh defining each key and joint rotations relative to bind pose. Use only DH_Skin POSITION primitive 0 for graph residuals, after named morphs. Eye targeting and extra tongue controls are relative to the head.','fixedTopology':{'mesh':'DH_Skin','primitive':0,'nodeIndexMatchesPrimitive':True,'morphOrdering':'rig.json -> face','baseCoordinates':'undeformed glTF local meters; no arbitrary facial-coordinate normalization'},'sources':{'identity':'reference/model.png','highFrequencySkinPrior':'reference/detail/front-neutral.png registered to the original facial landmarks; original supplies identity/color','unseenGeometry':'reference-actor.glb head body and oral anatomy prior','hair':'Visible frontal hair reprojected on shortened and contour-fitted volumetric mesh; sides and loose strands are modeled.','poreNormal':'procedural anisotropic pore depressions, not measured individual pores'}}
    meta['geometryEyes']=optics
    meta['eyelidDetailMeshes']=patches;meta['lashStrands']=lash_counts
    tmp_meta=OUT/'metadata.writing.json';tmp_meta.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8');tmp_meta.replace(OUT/'metadata.json')
    metrics={'sourceSkinVertices':original_count,'refinedSkinVertices':len(p),'refinedSkinFaces':len(f),'skinMorphChannels':len(morph),'preservedRigChannels':sum(n in morph for n in channels),'skinReprojectedTriangles':total,'frontalHairPolygons':hairfaces,'lidMargins':lids,'lidGlobeCorrection':stats,'eyelidLandmarkMeasurement':geom_report(p,morph,idx),'upperLipLowerLipSeparationMm':{str(t):round(float(np.linalg.norm((p[idx[13]]+t*morph['jawOpen'][idx[13]])-(p[idx[14]]+t*morph['jawOpen'][idx[14]]))*1000),3) for t in [0,.5,1]},'graphMatchesGLBPosition':np.array_equal(g.array(d['meshes'][0]['primitives'][0]['attributes']['POSITION']),p),'constructionSeconds':round(time.perf_counter()-start,2),'caveat':'Lid gap measures picked canonical landmarks, not full contact along all vertices. Pore detail is a material prior.'}
    (ROOT/'evidence/detail-asset-geometry.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print('GLB & METADATA READY',MODEL.stat().st_size,flush=True)
    if not skip_scene: subprocess.run([str(BLENDER),'-b','--factory-startup','--python-exit-code','1','-P',str(Path(__file__).resolve()),'--','--blender-stage'],cwd=ROOT,check=True)


def blender_stage():
    import bpy
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(MODEL))
    scene=bpy.context.scene;meta=json.loads((OUT/'metadata.json').read_text(encoding='utf8'))
    def xyz(v):return Vector((v[0],-v[2],v[1]))
    def face(obj,point):obj.rotation_euler=(point-obj.location).to_track_quat('-Z','Y').to_euler()
    center=xyz(meta['targets']['head']);eyes=xyz(meta['targets']['eyes']);mouth=xyz(meta['targets']['mouth'])
    def camera(name,angle,focus,scale,elev=.0):
        dat=bpy.data.cameras.new(name);dat.type='ORTHO';dat.ortho_scale=scale; obj=bpy.data.objects.new(name,dat);scene.collection.objects.link(obj)
        rad=np.deg2rad(angle);obj.location=focus+Vector((math.sin(rad)*1.7,-math.cos(rad)*1.7,elev));face(obj,focus);return obj
    world=bpy.data.worlds.new('Portrait studio environment');world.use_nodes=True;world.node_tree.nodes['Background'].inputs[0].default_value=(.21,.25,.32,1);world.node_tree.nodes['Background'].inputs[1].default_value=.50;scene.world=world
    def area(name,offset,power,size,color):
        dat=bpy.data.lights.new(name,'AREA');dat.energy=power;dat.shape='DISK';dat.size=size;dat.color=color
        obj=bpy.data.objects.new(name,dat);scene.collection.objects.link(obj);obj.location=center+Vector(offset);face(obj,center)
    area('Portrait soft key',(-.48,-.64,.48),19,.52,(1,.92,.86));area('Large bounce',(.58,-.35,.04),7.5,.62,(.86,.93,1));area('Hair separation',(.42,.18,.65),21,.40,(.91,.95,1))
    front=camera('01 Face',0,center+Vector((0,0,.008)),.296);three=camera('02 Three quarter',35,center,.30,.02);eye=camera('03 Right eye',-10,xyz(meta['targets']['rightEye']),.077,.008);lip=camera('04 Lips',12,mouth,.10)
    scene.camera=front;scene.render.engine='CYCLES';scene.cycles.samples=15;scene.cycles.use_denoising=True;scene.cycles.device='CPU';scene.render.threads_mode='FIXED';scene.render.threads=10
    scene.render.resolution_x=640;scene.render.resolution_y=690;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG';scene.view_settings.view_transform='AgX'
    bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'assets/detailed-actor.blend'))
    def pose(name,value):
        for o in scene.objects:
            if o.type!='MESH' or not o.data.shape_keys:continue
            block=o.data.shape_keys.key_blocks.get(name)
            if block:block.value=value
    for name,cam,close,op in [('front',front,0,0),('three-quarter',three,0,0),('eye',eye,0,0),('blink',eye,1,0),('mouth',lip,0,.78)]:
        pose('eyeBlinkLeft',close);pose('eyeBlinkRight',close);pose('jawOpen',op)
        scene.camera=cam
        if name in ['eye','blink','mouth']:scene.render.resolution_x=660;scene.render.resolution_y=450
        scene.render.filepath=str(ROOT/('evidence/detail-asset-'+name+'.png'));bpy.ops.render.render(write_still=True)


if __name__=='__main__':
    if '--inspect' in sys.argv:inspect_source()
    elif '--blender-stage' in sys.argv:blender_stage()
    else:build('--no-scene' in sys.argv)
