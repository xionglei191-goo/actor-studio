"""Run with Blender in background mode; inspect source datablocks without rendering or saving the scenes."""
import collections
import json
from pathlib import Path
import struct

import bpy
from mathutils import Vector


ROOT = Path(__file__).resolve().parent


def fbx_geometry(file):
    data=file.read_bytes()
    assert data.startswith(b"Kaydara FBX Binary  ")
    version=struct.unpack_from("<I",data,23)[0]
    head=struct.Struct("<QQQB" if version>=7500 else "<IIIB")
    def nodes(begin,end):
        offset=begin
        while offset+head.size<=end:
            stop,nprops,nbytes,nlen=head.unpack_from(data,offset)
            if not stop: break
            assert offset<stop<=len(data)
            nstart=offset+head.size
            props=nstart+nlen
            yield data[nstart:props].decode("ascii"),props,nprops,props+nbytes,stop
            offset=stop
    def first_scalars(begin,count):
        result=[]
        for _ in range(count):
            t=chr(data[begin]);begin+=1
            if t in "SRC":
                if t=="C":result.append(bool(data[begin]));begin+=1
                else:
                    length=struct.unpack_from("<I",data,begin)[0];begin+=4
                    result.append(data[begin:begin+length].decode("utf-8","replace") if t=="S" else None)
                    begin+=length
            elif t in "YILFD":
                f={"Y":"<h","I":"<i","L":"<q","F":"<f","D":"<d"}[t]
                result.append(struct.unpack_from(f,data,begin)[0]);begin+=struct.calcsize(f)
            else:break
        return result
    roots=list(nodes(27,len(data)))
    _,_,_,start,end=next(n for n in roots if n[0]=="Objects")
    kinds=collections.Counter()
    tagged=[]
    for cls,props,nprops,_,_ in nodes(start,end):
        values=first_scalars(props,min(3,nprops))
        subtype=values[2] if len(values)>2 and isinstance(values[2],str) else ""
        kinds[f"{cls}/{subtype}"]+=1
        if cls in ["Geometry","Deformer","AnimationStack","AnimationLayer","NodeAttribute","Model"]:
            name=values[1].split("\x00",1)[0] if len(values)>1 and isinstance(values[1],str) else ""
            tagged.append({"class":cls,"subtype":subtype,"name":name})
    return {"fbxVersion":version,"objectKinds":dict(kinds),"namedGeometryAndRigObjects":tagged}


def scene_summary():
    meshes=[]
    for obj in bpy.data.objects:
        if obj.type!="MESH":continue
        m=obj.data
        keys=[k.name for k in m.shape_keys.key_blocks] if m.shape_keys else []
        shapes=collections.Counter(len(poly.vertices) for poly in m.polygons)
        corners=[obj.matrix_world @ Vector(c) for c in obj.bound_box]
        low=[min(v[k] for v in corners) for k in range(3)]
        high=[max(v[k] for v in corners) for k in range(3)]
        meshes.append({"object":obj.name,"mesh":m.name,"vertices":len(m.vertices),"faces":len(m.polygons),
          "polygonsByVertexCount":dict(shapes),"trianglesWhenTriangulated":sum((n-2)*count for n,count in shapes.items()),
          "UVLayers":[s.name for s in m.uv_layers],"shapeKeys":keys,"vertexGroups":len(obj.vertex_groups),
          "worldBoundsBlenderUnits":[low,high],"worldDimensionsFromBounds":[b-a for a,b in zip(low,high)],
          "worldMatrix":[list(row) for row in obj.matrix_world],
          "modifiers":[{"type":md.type,"name":md.name,"viewLevels":getattr(md,"levels",None),
                        "renderLevels":getattr(md,"render_levels",None)} for md in obj.modifiers],
          "materials":[mat.name for mat in m.materials if mat]})
    def value(x):
        if isinstance(x,(bool,int,float,str)):return x
        try:return list(x)
        except (TypeError,ValueError):return str(type(x).__name__)
    def graph(tree,depth=0):
        if tree is None or depth>3:return {}
        nodes=[]
        for n in tree.nodes:
            info={"name":n.name,"label":n.label,"type":n.bl_idname}
            for attr in ["operation","blend_type","space","uv_map","attribute_name","data_type"]:
                if hasattr(n,attr):info[attr]=getattr(n,attr)
            if getattr(n,"image",None):info.update(image=n.image.name,imageColorSpace=n.image.colorspace_settings.name)
            if n.type=="GROUP":info["group"]=n.node_tree.name;info["subgraph"]=graph(n.node_tree,depth+1)
            if n.type in ("MIX_RGB","MATH","VECT_MATH","NORMAL_MAP","BUMP","MIX","BSDF_PRINCIPLED","DISPLACEMENT","INVERT","VALTORGB","CURVE_RGB"):
                info["defaults"]={inp.name:value(inp.default_value) for inp in n.inputs if not inp.is_linked and hasattr(inp,"default_value")}
            if n.type=="VALTORGB":info["ramp"]=[[p.position,list(p.color)] for p in n.color_ramp.elements]
            nodes.append(info)
        links=[[l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name] for l in tree.links]
        return {"nodes":nodes,"links":links}
    materials={m.name:graph(m.node_tree) for m in bpy.data.materials if m.use_nodes}
    units=bpy.context.scene.unit_settings
    return {"objects":len(bpy.data.objects),"meshes":meshes,"armatures":[a.name for a in bpy.data.armatures],
       "actions":[a.name for a in bpy.data.actions],"shapeKeyDatablocks":[k.name for k in bpy.data.shape_keys],
       "unitSystem":units.system,"unitScaleLength":units.scale_length,"displayLengthUnit":units.length_unit,
       "materialGraphs":materials,
       "images":[{"name":im.name,"filename":Path(im.filepath.replace("\\","/")).name,"packed":bool(im.packed_file)}
                 for im in bpy.data.images if im.source=="FILE"]}


def main():
    blend=ROOT/"Blender/Blender Scene.blend"
    bpy.ops.wm.open_mainfile(filepath=str(blend),load_ui=False,use_scripts=False)
    report={"BlenderVersion":bpy.app.version_string,"operation":"CPU-only datablock inspection; auto-execution disabled; source scenes never saved.",
            "originalScene":scene_summary()}
    originals={str(f.relative_to(ROOT)).replace("\\","/"):fbx_geometry(f) for f in sorted((ROOT/"FBX").glob("*.fbx"))}
    report["nativeFBXObjects"]=originals
    bpy.ops.wm.read_factory_settings(use_empty=True)
    head=str(ROOT/"FBX/Head.fbx")
    if "fbx_import" in dir(bpy.ops.wm):
        bpy.ops.wm.fbx_import(filepath=head)
    else:
        bpy.ops.import_scene.fbx(filepath=head)
    report["importedHeadFBX"]=scene_summary()
    obj=(ROOT/"OBJ/Head.obj").open(encoding="utf-8")
    with obj:
        obj_counts=collections.Counter(line.split(maxsplit=1)[0] for line in obj if line.startswith(("v ","vt ","vn ","f ","o ","g ")))
    report["headOBJ"]=dict(obj_counts)
    dest=ROOT/"source-geometry.json"
    dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("HEAD_SUMMARY",report["importedHeadFBX"]["meshes"],"original scene shapes",report["originalScene"]["shapeKeyDatablocks"],
          "original scene actions",report["originalScene"]["actions"],"original scene armatures",report["originalScene"]["armatures"])
    print("HEAD_NATIVE",originals["FBX/Head.fbx"]["objectKinds"])


if __name__=="__main__":
    main()
