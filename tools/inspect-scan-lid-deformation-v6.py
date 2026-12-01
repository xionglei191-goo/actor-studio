"""Plot actual frontmost scan-vertex blink displacements and normal rotations."""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("pre",Path(__file__).with_name("prepare-scan-eyelids-v6.py"))
pre=importlib.util.module_from_spec(spec);spec.loader.exec_module(pre)


def shape(mesh,metadata):
    meta=json.loads(metadata.read_text());p=ROOT/'assets/private/ten24-head/runtime'/meta["file"]
    data=gzip.decompress(p.read_bytes());positions=mesh.xyz.copy();normals=mesh.normals.copy()
    for rec in meta['meshes']:
        if rec['mesh']!='Head':continue
        n=rec['count'];ids=np.frombuffer(data,'<u4',n,rec['indicesOffset'])
        state=meta['pitch'].index(0)*len(meta['blink'])+meta['blink'].index(1)
        q=np.frombuffer(data,'<i2',6*n,rec['samples'][state]).reshape(-1,6)
        positions[ids]+=q[:,:3]*meta['positionScaleLocal']@mesh.matrix[:3,:3].T
        normals[ids]+=q[:,3:]*meta['normalScale']
    return positions,pre.unit(normals)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    meshes,eyes=pre.load_scan();mesh=meshes['Head'];e=eyes['Left']
    p0,n0=shape(mesh,args.before);p1,n1=shape(mesh,args.after)
    v=mesh.xyz
    x=np.linspace(10,48,399);y=np.linspace(-7,23,316);gx,gy=np.meshgrid(x,y)
    m=(v[:,0]>8)&(v[:,0]<50)&(v[:,1]>-9)&(v[:,1]<25)&(v[:,2]>0)
    surface=pre.depth_raster(v,mesh.faces,8.,-9.,.11,390,311)
    iv=np.where(m)[0];z=map_coordinates(surface,[(v[iv,1]+9)/.11,(v[iv,0]-8)/.11],order=1,mode='nearest')
    iv=iv[v[iv,2]>z-.55];tree=cKDTree(v[iv,:2]);dist,nearest=tree.query(np.c_[gx.ravel(),gy.ravel()])
    angle=lambda a,b:np.degrees(np.arccos(np.clip((a*b).sum(1),-1,1)))
    values=[p0[:,2]-v[:,2],p1[:,2]-v[:,2],p1[:,2]-p0[:,2],angle(n0,mesh.normals),angle(n1,mesh.normals),angle(n1,n0)]
    fig,axes=plt.subplots(2,3,figsize=(11.4,6.8),layout='constrained')
    names=['prior anterior ΔZ','updated anterior ΔZ','updated minus prior ΔZ','prior normal change','updated normal change','between-pose normals']
    for i,(ax,val,name) in enumerate(zip(axes.flat,values,names)):
        field=val[iv[nearest]].reshape(gx.shape);field[dist.reshape(gx.shape)>.72]=np.nan
        lim=(3 if i<3 else 36) if i%3!=2 else (2 if i<3 else 26)
        image=ax.imshow(field,origin='lower',extent=[x[0],x[-1],y[0],y[-1]],cmap='coolwarm' if i<3 else 'magma',vmin=-lim if i<3 else 0,vmax=lim)
        ax.plot(e.x,e.upper,color='white',lw=.7);ax.plot(e.x,e.lower,color='white',lw=.7)
        ax.set_title(name);ax.set_aspect('equal');fig.colorbar(image,ax=ax,shrink=.65,label='mm' if i<3 else 'deg')
    fig.savefig(args.output,dpi=145);plt.close(fig)
