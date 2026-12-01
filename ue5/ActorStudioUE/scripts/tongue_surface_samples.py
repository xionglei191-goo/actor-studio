"""Capture the posed oral triangles and active thickness material at a selected facial LOD."""
import gzip
import json
from pathlib import Path

import unreal


def calibration_poses():
    poses = {"0.0_rest": [0., 0., 0., 0., 0.]}
    for jaw in (.08, .24):
        for name, shape in zip(("rest", "tip", "blade", "back", "drop"),
                               ([0,0,0,0], [.8,0,0,0], [0,.8,0,0], [0,0,.8,0], [0,0,0,.8])):
            poses[f"{jaw}_{name}"] = [jaw, *shape]
        poses[f"{jaw}_raised"] = [jaw, .8, .75, .10, .08]
    return poses


def xyz(v):
    return [round(float(a), 5) for a in (v.x, v.y, v.z)]


class TongueSurfaceSamples:
    def __init__(self, lod=0, *, dental_frame=False):
        if lod not in (0, 1, 2):
            raise ValueError("The studio face has oral geometry at LODs 0, 1 and 2")
        self.lod = lod
        self.dental_frame = dental_frame
        self.data = {"poses": {}, "lod": lod}

    def topology(self, mesh, dm):
        indices = dm.get_all_triangle_indices(False)[1].convert_triangle_list_to_array()
        materials = dm.get_all_triangle_material_i_ds()[1].convert_index_list_to_array()
        slots = [str(n).lower() for n in mesh.get_material_slot_names()]
        oral = [i for i, name in enumerate(slots) if any(k in name for k in ("teeth", "tongue", "oral", "mouth"))]
        if len(oral) != 1:
            raise ValueError(f"Expected a single oral material at LOD {self.lod}, got {slots}")
        self.triangle_ids = [i for i, m in enumerate(materials) if m == oral[0]]
        faces = [[indices[i].x, indices[i].y, indices[i].z] for i in self.triangle_ids]
        self.vertices = sorted({v for face in faces for v in face})
        remap = {v: i for i, v in enumerate(self.vertices)}
        uv = {}
        last_corner = {}
        for face, i in zip(faces, self.triangle_ids):
            values = dm.get_triangle_u_vs(0, i)
            if not values[-1]:
                raise ValueError("Missing oral UV0")
            for j, (vertex, coord) in enumerate(zip(face, values[-4:-1])):
                uv[vertex] = [coord.x, coord.y]
                last_corner[remap[vertex]] = (i, j)
        # Render-buffer vertices are split at seams. Read normals at the same corner as the UV.
        self.vertex_samples = {}
        for vertex, (tri, corner) in last_corner.items():
            self.vertex_samples.setdefault(tri, []).append((vertex, corner))
        material = mesh.get_material(oral[0])
        if isinstance(material, unreal.MaterialInstanceDynamic):
            scalar = material.get_scalar_parameter_value
        else:
            def scalar(name):
                return unreal.MaterialEditingLibrary.get_material_instance_scalar_parameter_value(material, name)
        gain = scalar("Tongue thinning gain")
        if self.dental_frame:
            self.data["posterior_drop_cm"] = scalar("Posterior Drop cm")
        parents = [material.get_path_name()]
        while isinstance(material, unreal.MaterialInstance):
            material = material.get_editor_property("parent")
            parents.append(material.get_path_name())
        self.data.update(gain=gain, parents=parents, uv=[uv[i] for i in self.vertices],
                         triangles=[([remap[v] for v in f], oral[0]) for f in faces])

    def capture(self, mesh, phase):
        dm = unreal.DynamicMesh()
        lod = unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.RENDER_DATA, lod_index=self.lod)
        options = unreal.GeometryScriptCopyMeshFromComponentOptions(want_normals=True, want_tangents=self.dental_frame, requested_lod=lod)
        unreal.GeometryScript_SceneUtils.copy_mesh_from_component(mesh, dm, options, False)
        positions = dm.get_all_vertex_positions(False)[1].convert_vector_list_to_array()
        if not positions:
            raise ValueError(f"No posed vertices at LOD {self.lod}. Use a rendering RHI.")
        if not self.data["poses"]:
            self.topology(mesh, dm)
        normals, tangents, bitangents = {}, {}, {}
        for i, corners in self.vertex_samples.items():
            if self.dental_frame:
                _, valid, normal, tangent, bitangent = dm.get_triangle_normal_tangents(i)
                if not valid:
                    raise ValueError("Missing the evaluated dental tangent frame")
                for vertex, j in corners:
                    key = "vector" + str(j)
                    normals[vertex] = xyz(getattr(normal, key))
                    tangents[vertex] = xyz(getattr(tangent, key))
                    bitangents[vertex] = xyz(getattr(bitangent, key))
                continue
            values = dm.get_triangle_normals(i)
            if not values[-1]:
                raise ValueError("Missing deformed oral normals")
            for vertex, j in corners:
                normals[vertex] = xyz(values[-4+j])
        self.data["poses"][phase] = {"positions": [xyz(positions[i]) for i in self.vertices],
                                    "normals": [normals[i] for i in range(len(self.vertices))]}
        if self.dental_frame:
            self.data["poses"][phase].update(tangents=[tangents[i] for i in range(len(self.vertices))],
                                             bitangents=[bitangents[i] for i in range(len(self.vertices))])

    def write(self, path: Path):
        with gzip.open(path, "wt", encoding="utf8") as out:
            json.dump(self.data, out, separators=(",", ":"))
