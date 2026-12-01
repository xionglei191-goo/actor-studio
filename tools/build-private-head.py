"""Export the locally licensed donor as a calibrated material/geometry baseline.
Run in Blender with the source .blend loaded and auto-execution disabled.
No source asset or published identity actor is overwritten.
"""
import hashlib,json
from pathlib import Path
import bpy
from mathutils import Matrix,Vector
root=Path(__file__).resolve().parents[1]
folder=root/'assets/private/ten24-head'
out=folder/'runtime';out.mkdir(parents=True,exist_ok=True)
objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
world={o.name:o.matrix_world.copy() for o in objects}
def bounds(o):
 pts=[world[o.name]@Vector(c) for c in o.bound_box]
 return [min(p[i] for p in pts) for i in range(3)],[max(p[i] for p in pts) for i in range(3)]
def center(o):
 a,b=bounds(o);return (Vector(a)+Vector(b))*.5
left=bpy.data.objects['Realtime Eyeball Left'];right=bpy.data.objects['Realtime Eyeball Right']
lc,rc=center(left),center(right);mid=(lc+rc)*.5
scale=63./(lc-rc).length
normalize=Matrix.Scale(scale,4)@Matrix.Translation(-mid)
report={'source':'../Blender/Blender Scene.blend','sourceSHA256':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),
 'units':'mm','front':'+Z after glTF export','up':'+Y after glTF export','interpupillaryDistanceMm':63,
 'scaleIsChosenCalibrationNotMeasuredIdentity':True,'originalEyeCenters':[list(lc),list(rc)],'sourceUnitsToMillimetres':scale,'meshes':{}}
bpy.ops.object.select_all(action='DESELECT')
for o in objects:
 o.parent=None;o.matrix_world=normalize@world[o.name]
 for modifier in o.modifiers:
  if modifier.type=='SUBSURF':
   level=2 if o.name=='Head' else 1 if o.name.startswith(('Lens','Realtime')) or o.name=='Eye Wet' else 0
   modifier.levels=modifier.render_levels=level
 o.data.materials.clear();m=bpy.data.materials.new('Study '+o.name);m.diffuse_color=(.5,.5,.5,1);o.data.materials.append(m)
 o.select_set(True)
 deps=bpy.context.evaluated_depsgraph_get();evaluated=o.evaluated_get(deps);mesh=evaluated.to_mesh()
 report['meshes'][o.name]={'vertices':len(mesh.vertices),'faces':len(mesh.polygons),'uv':bool(mesh.uv_layers),'sourceBaseVertices':len(o.data.vertices)}
 evaluated.to_mesh_clear()
bpy.context.view_layer.objects.active=bpy.data.objects['Head']
target=out/'source-head.glb'
bpy.ops.export_scene.gltf(filepath=str(target),export_format='GLB',use_selection=True,export_apply=True,
 export_animations=False,export_cameras=False,export_lights=False,export_yup=True,export_materials='EXPORT')
report['asset']=target.name;report['assetSHA256']=hashlib.sha256(target.read_bytes()).hexdigest()
(out/'source-head.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('HEAD_STUDY_EXPORT',json.dumps(report))
