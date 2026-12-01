"""Build a camera-facing, skinned photographic surface with true facial topology and MPFB shape keys."""
import hashlib
import io
import json
import re
import struct
import sys
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image
from scipy.spatial import Delaunay, cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.rig import FACE
from tools.bake_face import OVAL,EYES


class GLB:
    def __init__(self):
        self.bin=bytearray()
        self.doc={"asset":{"version":"2.0","generator":"Actor Studio portrait fitter"},
                  "scene":0,"scenes":[{"nodes":[0]}],"nodes":[],"meshes":[],"skins":[],
                  "accessors":[],"bufferViews":[],"materials":[],"images":[],"textures":[],
                  "samplers":[{"wrapS":33071,"wrapT":33071}],
                  "extensionsUsed":["KHR_materials_unlit"]}

    def view(self, blob):
        self.bin.extend(bytes((-len(self.bin))%4))
        view={"buffer":0,"byteOffset":len(self.bin),"byteLength":len(blob)}
        self.bin.extend(blob);self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"])-1

    def array(self,data,kind,dtype="float32",limits=False):
        data=np.ascontiguousarray(data,dtype=dtype)
        c={"float32":5126,"uint16":5123,"uint32":5125}[dtype]
        item=dict(bufferView=self.view(data.tobytes()),componentType=c,count=len(data),type=kind)
        if limits:
            item.update(min=data.min(axis=0).tolist(),max=data.max(axis=0).tolist())
        self.doc["accessors"].append(item);return len(self.doc["accessors"])-1

    def material(self,name,image=None,color=None):
        pbr=dict(metallicFactor=0,roughnessFactor=1)
        if image is not None:
            stream=io.BytesIO(); image.save(stream,format="PNG")
            self.doc["images"].append(dict(mimeType="image/png",bufferView=self.view(stream.getvalue())))
            self.doc["textures"].append({"source":len(self.doc["images"])-1,"sampler":0})
            pbr["baseColorTexture"]={"index":len(self.doc["textures"])-1}
        if color is not None:pbr["baseColorFactor"]=color
        self.doc["materials"].append(dict(name=name,pbrMetallicRoughness=pbr,doubleSided=True,
                                      alphaMode="MASK",alphaCutoff=.18,extensions={"KHR_materials_unlit":{}}))
        return len(self.doc["materials"])-1

    def save(self,path):
        self.doc["buffers"]=[{"byteLength":len(self.bin)}]
        js=json.dumps(self.doc,separators=(",",":")).encode()
        js+=b" "*((-len(js))%4);self.bin.extend(bytes((-len(self.bin))%4))
        path.write_bytes(struct.pack("<4sII",b"glTF",2,28+len(js)+len(self.bin))+
            struct.pack("<I4s",len(js),b"JSON")+js+struct.pack("<I4s",len(self.bin),b"BIN\0")+self.bin)


def matte(photo,cache):
    options=vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(cache/"portrait-segmenter.tflite")),
                                         output_confidence_masks=True)
    with vision.ImageSegmenter.create_from_options(options) as segmenter:
        result=segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB,data=photo))
        foreground=1-result.confidence_masks[0].numpy_view().squeeze().copy()
    # Edge-aware upsampling follows the original hair luminance at the silhouette.
    gray=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype("float32")/255
    avg=lambda u:cv2.boxFilter(u,-1,(15,15))
    ma=avg(gray);mb=avg(foreground)
    slope=(avg(gray*foreground)-ma*mb)/(avg(gray*gray)-ma*ma+.0009)
    alpha=(avg(slope)*gray+avg(mb-slope*ma)).clip(0,1)
    _,components,stats,_=cv2.connectedComponentsWithStats(np.uint8(alpha>.32))
    core=np.uint8(components==1+np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    alpha*=cv2.dilate(core,np.ones((5,5),np.uint8))
    if alpha.mean()<.12:raise ValueError("Portrait segmentation did not cover torso and hair")
    return alpha


def oral_texture(cache):
    dental=np.asarray(Image.open(cache/"dental-front.png").convert("RGB"),dtype="f")
    height,width=dental.shape[:2]
    u,v=np.meshgrid(np.linspace(0,1,384),np.linspace(0,1,160))
    side=abs(2*u-1)
    sx=(.07+.86*u)*(width-1)
    # Lower edge of the upper incisors and canines in the fitted front dental render.
    edge=np.interp(sx/(width-1),[0,.07,.14,.20,.27,.36,.41,.49,.50,.51,.59,.64,.73,.80,.86,.93,1],
                   [.33,.40,.47,.49,.53,.53,.56,.56,.54,.56,.56,.53,.53,.49,.47,.40,.33])
    sy=((.435-.078*side**2)+v*.40)*(height-1)
    tooth=cv2.remap(dental,sx.astype('f'),sy.astype('f'),cv2.INTER_LINEAR)
    tooth*=((.97-.56*side**2)*(.76+.24*np.minimum(1,v/.12)))[...,None]
    visible=np.clip((edge*(height-1)-sy)/1.7+.5,0,1)
    visible*=np.clip((1-side)/.15,0,1)
    tongue=np.exp(-((u-.5)/.38)**2-((v-.94)/.24)**2)
    reflected=np.exp(-((u-.48)/.45)**2-((v-.53)/.46)**2)
    cavity=np.array([36,12,18])+reflected[...,None]*[14,7,8]+tongue[...,None]*[65,23,27]
    shade=(1-.45*side**2)[...,None]
    rgb=visible[...,None]*tooth+(1-visible[...,None])*cavity*shade
    return Image.fromarray(np.uint8(np.clip(rgb,0,255)))


def build():
    cache=ROOT/".cache";out=ROOT/"assets"
    photo=np.array(Image.open(ROOT/"reference/model.png").convert("RGB"))
    h,w=photo.shape[:2]; unit=2/h
    raw=np.array(json.loads((cache/"portrait-landmarks.json").read_text())["landmarks"])
    uv=raw[:468,:2]*[w,h]
    alpha=matte(photo,cache)
    rgba=np.dstack([photo,np.uint8(alpha*255)])
    # Only observed studio pixels contribute to the background plate.
    target=(384,round(384*h/w))
    small=cv2.resize(photo,target,interpolation=cv2.INTER_AREA)
    missing=cv2.resize(np.uint8(alpha>.05)*255,target)
    clean=cv2.inpaint(small,cv2.dilate(missing,np.ones((7,7),np.uint8)),9,cv2.INPAINT_TELEA)
    Image.fromarray(cv2.GaussianBlur(clean,(9,9),2.5)).save(out/"studio-plate.jpg",quality=92)
    oval=uv[OVAL].astype("f")
    grid=np.stack(np.meshgrid(np.linspace(0,w-1,61),np.linspace(0,h-1,49)),-1).reshape(-1,2)
    grid=np.array([p for p in grid if cv2.pointPolygonTest(oval,tuple(p),True)<-4])
    points=np.vstack([uv,grid])
    basis=np.r_[OVAL,np.arange(468,len(points))]
    outer=basis[Delaunay(points[basis]).simplices]
    outer=np.array([tri for tri in outer if cv2.pointPolygonTest(oval,tuple(points[tri].mean(axis=0)),False)<0])
    links=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    facial=[[links[i].start,links[i].end,links[i+1].end] for i in range(0,len(links),3)]
    triangles=np.vstack([np.asarray(facial),outer])
    xy=points.copy();xy[:,0]=(xy[:,0]-w/2)*unit;xy[:,1]=(h/2-xy[:,1])*unit
    zz=-raw[:468,2]*w*unit
    xmid=uv[1,0]; jaw=uv[152,1]; radius=np.ptp(oval[:,0])/2
    nose_z=zz[1];chin_z=zz[152]
    dd,nn=cKDTree(uv[OVAL]).query(grid)
    border_z=zz[np.array(OVAL)[nn]]
    lateral=np.abs(grid[:,0]-xmid)/radius
    far=chin_z-.13-.042*lateral**2
    base=far+(border_z-far)*np.exp(-dd/(radius*.45))
    base=np.maximum(base,chin_z-.5)
    pos=np.column_stack([xy,np.r_[zz,base]])
    # Continue the cut lower edge of the jacket below the camera's field of view.
    pos[points[:,1]>=h-1.01,1]-=.18
    base_geo=np.array(json.loads((cache/"fitted-mesh.json").read_text())["mapping"])
    scale=np.linalg.norm(xy[33]-xy[263])/np.linalg.norm(base_geo[33]-base_geo[263])
    source=(cache/"humanforge/src/human/faceMap.ts").read_text(encoding="utf8")
    ids=np.fromstring(re.search(r"vertex: Uint16Array\.from\(\[([^\]]+)",source).group(1),sep=",",dtype=int)
    deltas=np.zeros((len(FACE),len(pos),3),"f")
    with zipfile.ZipFile(cache/"faceunits01.zip") as archive:
        for k,name in enumerate(FACE):
            with archive.open("targets/faceunits/"+name+".target") as file:
                lines=[line for line in file if line.strip()[:1].isdigit()]
            if not lines:continue
            entries=np.loadtxt(lines,ndmin=2)
            lookup=np.zeros((max(ids.max(),int(entries[:,0].max()))+1,3))
            lookup[entries[:,0].astype(int)]=entries[:,1:4]*.1*scale
            deltas[k,:468]=lookup[ids]
            deltas[k,468:]=deltas[k,np.array(OVAL)[nn]]*np.exp(-dd[:,None]/23)
    # Eyelid contact and the lip aperture are calibrated to this subject's photographed anatomy.
    for ring,side in zip(EYES,["Right","Left"]):
        ring=np.array(ring); a,b=ring[:9],ring[[0,15,14,13,12,11,10,9,8]]
        k=FACE.index("eyeBlink"+side)
        for lower,upper in zip(a[1:-1],b[1:-1]):
            span=pos[lower]-pos[upper];deltas[k,upper]=span*.82;deltas[k,lower]=-span*.18
    mouth_height=np.linalg.norm(pos[33]-pos[263])*.155
    inner_low=[61,146,91,181,84,17,314,405,321,375,291,95,88,178,87,14,317,402,318,324]
    for idx in inner_low:
        effect=np.clip(1-abs(points[idx,0]-uv[13,0])/(np.ptp(uv[[61,291],0])*.59),0,1)
        deltas[FACE.index("jawOpen"),idx,1]=min(deltas[FACE.index("jawOpen"),idx,1],-mouth_height*effect)
    glb=GLB()
    doc=glb.doc
    # Local bind transforms use the measured shoulder width and face center.
    shoulder_y=jaw+.63*radius
    bone_specs=[("Spine",None,(xmid,h*.97)),("Spine1",0,(xmid,h*.88)),("Spine2",1,(xmid,h*.77)),
                ("Head",2,(xmid,jaw+.22*radius)),("LeftShoulder",2,(xmid+radius,shoulder_y)),
                ("RightShoulder",2,(xmid-radius,shoulder_y)),("LeftArm",4,(xmid+2*radius,shoulder_y+30)),
                ("RightArm",5,(xmid-2*radius,shoulder_y+30))]
    pivots=np.array([[(x-w/2)*unit,(h/2-y)*unit,chin_z-.12] for _,_,(x,y) in bone_specs])
    doc["nodes"].append({"name":"Reference portrait","children":[1]})
    for j,(name,parent,_) in enumerate(bone_specs):
        children=[k+1 for k,(_,p,_) in enumerate(bone_specs) if p==j]
        node={"name":name,"translation":(pivots[j] if parent is None else pivots[j]-pivots[parent]).tolist()}
        if children:node["children"]=children
        doc["nodes"].append(node)
    inverse=np.tile(np.eye(4),(len(pivots),1,1))
    inverse[:,:3,3]=-pivots
    doc["skins"].append({"joints":list(range(1,len(pivots)+1)),"skeleton":1,
                         "inverseBindMatrices":glb.array(inverse.transpose(0,2,1).reshape(-1,16),"MAT4")})
    def weights(p):
        x,y=p.T
        head=np.clip((jaw+1.10*radius-y)/(.96*radius),0,1)
        sleeve=(1-head)*np.clip((abs(x-xmid)-radius*.68)/(radius*1.38),0,1)
        arm=sleeve*np.clip((abs(x-xmid)-radius*1.65)/(.75*radius),0,1)
        torso=1-head-sleeve; bottom=np.clip((y-.73*h)/(.27*h),0,1)
        side=np.where(x>xmid,4,5)
        j=np.column_stack([np.full(len(p),3),side,side+2,np.where(bottom>.65,0,np.where(bottom>.23,1,2))])
        v=np.column_stack([head,sleeve-arm,arm,torso])
        return j,v
    def part(name,vertices,indices,texture_coords,morphs,material,pixel_points):
        j,v=weights(pixel_points)
        attrs={"POSITION":glb.array(vertices,"VEC3",limits=True),"TEXCOORD_0":glb.array(texture_coords,"VEC2"),
               "JOINTS_0":glb.array(j,"VEC4","uint16"),"WEIGHTS_0":glb.array(v,"VEC4")}
        primitive={"attributes":attrs,"material":material,"indices":glb.array(indices.reshape(-1),"SCALAR","uint16")}
        primitive["targets"]=[{"POSITION":glb.array(d,"VEC3",limits=True)} for d in morphs]
        doc["meshes"].append({"name":name,"primitives":[primitive],"weights":[0.]*len(FACE),"extras":{"targetNames":FACE}})
        doc["nodes"][0]["children"].append(len(doc["nodes"]))
        doc["nodes"].append({"mesh":len(doc["meshes"])-1,"name":name,"skin":0})
    face_material=glb.material("Photographed visible surface",Image.fromarray(rgba))
    part("Face, hair and tailoring",pos,triangles,points/[w,h],deltas,face_material,points)
    for ring,side in zip(EYES,["Right","Left"]):
        ring=np.array(ring);center=points[ring].mean(axis=0)
        # Inset eyeball sits behind the opening. The texture uses the original iris and sclera.
        eyepoints=center+(points[ring]-center)*1.30
        exy=np.column_stack([(eyepoints[:,0]-w/2)*unit,(h/2-eyepoints[:,1])*unit])
        eye=np.column_stack([exy,pos[ring,2]-.012])
        em=np.zeros((len(FACE),len(eye),3),"f")
        for d,offset in [("Up",(0,.012)),("Down",(0,-.012)),("In",(-.012 if side=="Left" else .012,0)),
                         ("Out",(.012 if side=="Left" else -.012,0))]:
            em[FACE.index("eyeLook"+d+side),:,:2]=offset
        part("Eye "+side,eye,Delaunay(eyepoints).simplices,points[ring]/[w,h],em,face_material,eyepoints)
    upper=np.array([78,191,80,81,82,13,312,311,310,415,308])
    lower=np.array([78,95,88,178,87,14,317,402,318,324,308])
    columns=len(upper)
    oral=glb.material("Fitted teeth and oral tissue",oral_texture(cache))
    def lip_strip(name,t0,t1):
        strips=[];moves=[];screens=[];coords=[]
        for t in (t0,t1):
            pts=(1-t)*pos[upper]+t*pos[lower]
            pts[:,2]-=.002
            strips.append(pts);moves.append((1-t)*deltas[:,upper]+t*deltas[:,lower])
            screens.append((1-t)*uv[upper]+t*uv[lower])
            x=screens[-1][:,0]
            coords.append(np.column_stack([(x-x[0])/(x[-1]-x[0]),np.full(columns,t)]))
        tris=[]
        for k in range(columns-1):
            tris.extend([[k,k+columns,k+1],[k+1,k+columns,k+columns+1]])
        part(name,np.concatenate(strips),np.array(tris),np.concatenate(coords),
             np.concatenate(moves,axis=1),oral,np.concatenate(screens))
    lip_strip("Upper dental edge",0,.32)
    lip_strip("Oral cavity",.32,1)
    path=out/"portrait-bust.glb";glb.save(path)
    report=dict(source_sha256=hashlib.sha256((ROOT/"reference/model.png").read_bytes()).hexdigest(),
                glb_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),vertices=len(pos),triangles=len(triangles),
                facial_landmarks=468,iris_landmarks=10,face_channels=len(FACE),visible_skeleton=[x[0] for x in bone_specs],
                source_size=[w,h],front_depth_span=float(np.ptp(zz)),alpha_fraction=float(alpha.mean()))
    (ROOT/"evidence/portrait-rig.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":build()
