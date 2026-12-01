import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
LAYOUT=json.loads((ROOT/"assets/rig.json").read_text(encoding="utf8"))
FACE=LAYOUT["face"];JOINTS=LAYOUT["joints"];BODY_IDS=LAYOUT["smplx_indices"]
OUTPUT_DIM=len(FACE)+(len(JOINTS)+1)*6
REST6=np.array([1,0,0,0,1,0],dtype='f')


def rotations6(vec):
    shape=vec.shape[:-1]
    matrix=Rotation.from_rotvec(vec.reshape(-1,3)).as_matrix()
    columns=matrix[:,:,:2].transpose(0,2,1).reshape(*shape,6)
    return (columns-REST6).astype('f')


def quaternions(encoded):
    encoded=np.asarray(encoded)+REST6
    x=encoded[...,0:3];x=x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
    y=encoded[...,3:];y=y-(x*y).sum(axis=-1,keepdims=True)*x
    y=y/np.maximum(1e-8,np.linalg.norm(y,axis=-1,keepdims=True))
    z=np.cross(x,y)
    matrix=np.stack([x,y,z],axis=-1)
    return Rotation.from_matrix(matrix.reshape(-1,3,3)).as_quat().reshape(*encoded.shape[:-1],4)
