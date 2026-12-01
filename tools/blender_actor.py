"""Create the editable portrait asset and reference cameras from the finished glTF."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(ROOT/"assets/reference-actor.glb"))
armature=next(o for o in bpy.context.scene.objects if o.type=="ARMATURE")
head=next(b for b in armature.data.bones if b.name.lower().endswith("head"))
center=armature.matrix_world@head.head_local
top=armature.matrix_world@head.tail_local
# Mesh limits are more reliable than the tail of a leaf bone on different importers.
skin=max((o for o in bpy.context.scene.objects if o.type=="MESH" and o.data.shape_keys),
         key=lambda obj:len(obj.data.vertices))
skin.name="Portrait skin"
graph=bpy.context.evaluated_depsgraph_get()
eyes=next(o for o in bpy.context.scene.objects if o.type=="MESH" and 'eyes-high-poly' in o.name)
eye_mesh=eyes.evaluated_get(graph)
eye_positions=[eye_mesh.matrix_world@v.co for v in eye_mesh.data.vertices]
eye_center=sum(eye_positions,Vector((0,0,0)))/len(eye_positions)
point=eye_center+Vector((0,0,-.044))
def look(obj,target):
    obj.rotation_euler=(target-obj.location).to_track_quat('-Z','Y').to_euler()
scene=bpy.context.scene
world=bpy.data.worlds.new("Cool studio");world.use_nodes=True
world.node_tree.nodes['Background'].inputs[0].default_value=(.19,.225,.31,1)
world.node_tree.nodes['Background'].inputs[1].default_value=.60
scene.world=world
def area(name,offset,power,size,color):
    light=bpy.data.lights.new(name,'AREA');light.energy=power;light.shape='DISK';light.size=size;light.color=color
    obj=bpy.data.objects.new(name,light);scene.collection.objects.link(obj)
    obj.location=point+Vector(offset);look(obj,point)
area("Softbox",(-1.25,-1.9,1.4),72,1.8,(1,.88,.78))
area("Fill",(1.4,-1.1,.55),50,1.5,(.78,.88,1))
area("Hair rim",(.7,.85,1.25),85,1.0,(.78,.85,1))
def camera(name,offset,target,scale):
    data=bpy.data.cameras.new(name);data.type='ORTHO';data.ortho_scale=scale
    obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj)
    obj.location=target+Vector(offset);look(obj,target);return obj
front=camera("Front",(0,-2.5,.006),point,.56)
side=camera("Three-quarter",(.98,-1.85,.065),point,.56)
medium=camera("Upper body",(0,-2.8,.07),point+Vector((0,0,-.24)),1.12)
scene.camera=front;scene.render.engine='CYCLES';scene.cycles.samples=14
scene.cycles.use_denoising=True;scene.cycles.device='CPU'
scene.render.threads_mode='FIXED';scene.render.threads=6
scene.render.resolution_x=680;scene.render.resolution_y=760;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.view_settings.view_transform='AgX'
if "--calibrate" in sys.argv:
    from bpy_extras.object_utils import world_to_camera_view
    graph=bpy.context.evaluated_depsgraph_get()
    for mat in skin.data.materials:
        for node in mat.node_tree.nodes:
            if node.type=='TEX_IMAGE' and node.image and node.image.colorspace_settings.name=='sRGB':
                node.image=bpy.data.images.load(str(ROOT/".cache/skin-base.png"))
    scene.camera=front
    bpy.context.view_layer.update()
    def pix(x,y,z):
        p=world_to_camera_view(scene,front,Vector((x,-z,y)))
        return [p.x*scene.render.resolution_x,(1-p.y)*scene.render.resolution_y]
    zero=pix(0,0,0)
    calibration=[[v[i]-zero[i] for i in range(2)] for v in [pix(1,0,0),pix(0,1,0),pix(0,0,1)]]+[zero]
    (ROOT/".cache/calibration.json").write_text(json.dumps(calibration))
    scene.render.filepath=str(ROOT/".cache/neutral-face.png")
    bpy.ops.render.render(write_still=True)
    sys.exit(0)
for obj in bpy.context.scene.objects:
    if obj.type=='MESH' and obj.data.shape_keys:
        obj.data.shape_keys.name=obj.name+" facial controls"
bpy.ops.file.pack_all()
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/"assets/reference-actor.blend"))
extents={}
for block in skin.data.shape_keys.key_blocks:
    if block==skin.data.shape_keys.reference_key:continue
    delta=max((v.co-skin.data.shape_keys.reference_key.data[i].co).length for i,v in enumerate(block.data))
    extents[block.name]=round(delta,7)
(ROOT/"evidence/mesh-controls.json").write_text(json.dumps(extents,indent=2))
for cam,name in [(front,'front'),(side,'three-quarter'),(medium,'upper-body')]:
    scene.camera=cam;scene.render.filepath=str(ROOT/f"evidence/{name}.png")
    bpy.ops.render.render(write_still=True)
