"""Rebuild the host-specific tongue surface on the approved dental arch in Unreal."""

import gzip
import json
import runpy
from pathlib import Path

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
PARENT = "/Game/BioHuman/Teeth/DentalArch/MI_Teeth_Baked"
FOLDER = "/Game/BioHuman/Mouth/PortraitTongue"
TEXTURES = {
    "Basecolor Baked": ("base", "T_StudioTongue_BC"),
    "Normal Baked": ("normal", "T_StudioTongue_N"),
    "SRM Baked": ("srm", "T_StudioTongue_SRM"),
}
SAMPLING = (
    "lod_group",
    "compression_settings",
    "compression_quality",
    "compression_no_alpha",
    "srgb",
    "flip_green_channel",
    "mip_gen_settings",
    "lod_bias",
    "max_texture_size",
    "filter",
    "address_x",
    "address_y",
)


def required(obj, description):
    if not obj:
        raise RuntimeError(description)
    return obj


def export_inputs(destination):
    directory = Path(destination)
    directory.mkdir(exist_ok=True, parents=True)
    parent = required(ASSETS.load_asset(PARENT), PARENT)
    for key, (filename, _) in TEXTURES.items():
        job = unreal.AssetExportTask()
        job.object = required(
            EDIT.get_material_instance_texture_parameter_value(parent, key), key
        )
        job.filename = str(directory / (filename + ".tga"))
        job.prompt = False
        job.automated = job.replace_identical = True
        job.exporter = unreal.TextureExporterTGA()
        required(unreal.Exporter.run_asset_export_task(job), job.filename)


def import_surface_textures():
    project = Path(
        unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
    )
    parent = required(ASSETS.load_asset(PARENT), PARENT)
    if (
        abs(
            EDIT.get_material_instance_scalar_parameter_value(
                parent, "Posterior Drop cm"
            )
            - 0.125
        )
        > 1e-5
    ):
        raise ValueError("Expected the approved lower dental arch")
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    imported = {}
    for key, (_, name) in TEXTURES.items():
        image = project / "Staging/PortraitTongue" / (name + ".png")
        if not image.is_file():
            raise FileNotFoundError(image)
        ref = required(
            EDIT.get_material_instance_texture_parameter_value(parent, key), key
        )
        job = unreal.AssetImportTask()
        job.filename = str(image)
        job.destination_path = FOLDER
        job.destination_name = name
        job.automated = job.replace_existing = True
        tools.import_asset_tasks([job])
        texture = required(ASSETS.load_asset(FOLDER + "/" + name), name)
        if not job.imported_object_paths:
            raise RuntimeError("Import failed for " + name)
        for prop in SAMPLING:
            original = ref.get_editor_property(prop)
            if texture.get_editor_property(prop) != original:
                texture.set_editor_property(prop, original)
        texture.set_editor_property("global_force_mip_levels_to_be_resident", True)
        required(ASSETS.save_loaded_asset(texture, False), name)
        imported[key] = texture
    return imported


SHAPE_FOLDER = FOLDER + "/Profile"
GAIN = "Tongue thinning gain"
MAX_FIELD_CM = 0.35


def export_tongue_geometry(destination, lod=0):
    """Export the neutral oral geometry, UVs and tongue skinning from a source LOD."""
    mesh = ASSETS.load_asset(
        "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host/Face/SKM_MHC_EastAsian_Host_FaceMesh"
    )
    dynamic = unreal.DynamicMesh()
    options = unreal.GeometryScriptCopyMeshFromAssetOptions()
    lod_spec = unreal.GeometryScriptMeshReadLOD(
        lod_type=unreal.GeometryScriptLODType.SOURCE_MODEL, lod_index=lod
    )
    unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
        required(mesh, "Missing face mesh"), dynamic, options, lod_spec
    )
    triangles = dynamic.get_all_triangle_indices(False)[
        1
    ].convert_triangle_list_to_array()
    materials = dynamic.get_all_triangle_material_i_ds()[
        1
    ].convert_index_list_to_array()
    positions = dynamic.get_all_vertex_positions(False)[
        1
    ].convert_vector_list_to_array()
    native = {
        b.index
        for b in dynamic.get_all_bones_info()[1]
        if "tongue" in str(b.name).lower()
    }
    weights = {}
    for i in range(len(positions)):
        _, bones, valid = dynamic.get_vertex_bone_weights(i)
        weights[i] = (
            round(sum(v.weight for v in bones if v.bone_index in native), 5)
            if valid
            else 0.0
        )
    counts = {}
    for triangle, section in zip(triangles, materials):
        if sum(weights[i] for i in (triangle.x, triangle.y, triangle.z)) > 1.5:
            counts[section] = counts.get(section, 0) + 1
    if not counts:
        raise ValueError("Missing tongue-bone weights")
    oral_section = max(counts, key=counts.get)

    def xyz(v):
        return [round(v.x, 6), round(v.y, 6), round(v.z, 6)]

    result = []
    for i, (triangle, section) in enumerate(zip(triangles, materials)):
        if section != oral_section:
            continue
        uv = dynamic.get_triangle_u_vs(0, i)
        if not uv[-1]:
            raise ValueError("Missing texture coordinates on the oral surface")
        result.append(
            [
                [triangle.x, triangle.y, triangle.z],
                [[round(p.x, 7), round(p.y, 7)] for p in uv[:3]],
            ]
        )
    used = {i for ids, _ in result for i in ids}
    data = {
        "v": {i: xyz(positions[i]) for i in used},
        "w": {i: weights[i] for i in used},
        "t": result,
        "geometry_section": oral_section,
    }
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode()))


def import_thickness():
    ref = required(
        ASSETS.load_asset("/Game/BioHuman/Teeth/DentalArch/T_LowerArchVector"),
        "Missing dental field",
    )
    project = Path(
        unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
    )
    image = project / "Staging/PortraitTongue/T_TongueThickness.png"
    if not image.is_file():
        raise FileNotFoundError(image)
    job = unreal.AssetImportTask()
    job.filename = str(image)
    job.destination_path = SHAPE_FOLDER
    job.destination_name = "T_TongueThickness"
    job.automated = job.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([job])
    tex = required(ASSETS.load_asset(SHAPE_FOLDER + "/T_TongueThickness"), str(image))
    for k in (*SAMPLING, "never_stream"):
        tip = ref.get_editor_property(k)
        if tip != tex.get_editor_property(k):
            tex.set_editor_property(k, tip)
    required(ASSETS.save_loaded_asset(tex, False), "Save tongue thickness field")
    return tex


def bind_thickness(root, texture):
    expressions = EDIT.get_material_expressions(root)
    found = [
        x
        for x in expressions
        if isinstance(x, unreal.MaterialExpressionScalarParameter)
        and str(x.get_editor_property("parameter_name")) == GAIN
    ]
    if found:
        if len(found) != 1:
            raise ValueError("Ambiguous tongue thinning parameter")
        return

    def node(cls, x, y):
        return required(EDIT.create_material_expression(root, cls, x, y), str(cls))

    def plug(src, out, dst, inp):
        required(
            EDIT.connect_material_expressions(src, out, dst, inp),
            f"Connect {out} to {inp}",
        )

    (destination,) = [
        n
        for n in expressions
        if isinstance(n, unreal.MaterialExpressionNamedRerouteDeclaration)
        and str(n.get_editor_property("name")) == "WPO"
    ]
    (current,) = EDIT.get_inputs_for_material_expression(root, destination)
    sample = node(unreal.MaterialExpressionTextureSample, -1350, 2230)
    sample.set_editor_property("texture", texture)
    sample.set_editor_property(
        "sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR
    )
    sample.set_editor_property(
        "mip_value_mode", unreal.TextureMipValueMode.TMVM_MIP_LEVEL
    )
    sample.set_editor_property("const_mip_value", 0)
    gain = node(unreal.MaterialExpressionScalarParameter, -1340, 2480)
    gain.set_editor_property("parameter_name", GAIN)
    gain.set_editor_property("default_value", 1.0)
    field = node(unreal.MaterialExpressionCustom, -960, 2240)
    field.set_editor_property(
        "description", "Tongue thickness following the posed surface normal"
    )
    inputs = []
    for name in ("HeightChannels", "Gain", "RestN", "PosedN", "RestUp"):
        pin = unreal.CustomInput()
        pin.set_editor_property("input_name", name)
        inputs.append(pin)
    field.set_editor_property("inputs", inputs)
    field.set_editor_property(
        "output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT3
    )
    code = """
float cm = (HeightChannels.r - HeightChannels.g) * FIELD_CM * max(0.0f, Gain);
if (abs(cm) < 0.000001f) return float3(0,0,0);
float3 n0 = normalize(RestN);
float3 n1 = normalize(PosedN);
float3 up = normalize(RestUp);
float cosine = clamp(dot(n0,n1),-1.0f,1.0f);
float3 axis = cross(n0,n1);
float3 carried = up + cross(axis,up) + cross(axis,cross(axis,up)) / max(1.0f+cosine,0.0001f);
if (cosine < -0.999f) {
    float3 helper = abs(n0.z) < 0.85f ? float3(0,0,1) : float3(1,0,0);
    float3 tangent = normalize(cross(n0,helper));
    carried = 2.0f*dot(tangent,up)*tangent - up;
}
return normalize(carried) * cm;
"""
    field.set_editor_property("code", code.replace("FIELD_CM", f"{MAX_FIELD_CM}f"))
    plug(sample, "RGB", field, "HeightChannels")
    plug(gain, "", field, "Gain")
    rest_normal = node(unreal.MaterialExpressionPreSkinnedNormal, -1510, 2750)
    current_normal = node(unreal.MaterialExpressionVertexNormalWS, -1200, 2870)
    up = node(unreal.MaterialExpressionConstant3Vector, -1510, 3000)
    up.set_editor_property("constant", unreal.LinearColor(0, 0, 1, 1))

    def world_direction(value, y):
        transform = node(unreal.MaterialExpressionTransform, -1230, y)
        transform.set_editor_property(
            "transform_source_type",
            unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
        )
        transform.set_editor_property(
            "transform_type", unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD
        )
        plug(value, "", transform, "")
        return transform

    plug(world_direction(rest_normal, 2730), "", field, "RestN")
    plug(world_direction(up, 3010), "", field, "RestUp")
    plug(current_normal, "", field, "PosedN")
    add = node(unreal.MaterialExpressionAdd, -300, 2190)
    plug(current, "", add, "A")
    plug(field, "", add, "B")
    plug(add, "", destination, "")
    EDIT.recompile_material(root)


def build_shape_material(imported):
    field = import_thickness()
    original = required(ASSETS.load_asset(PARENT), PARENT)
    chain = [original]
    while not isinstance(chain[-1], unreal.Material):
        chain.append(chain[-1].get_editor_property("parent"))
    originals = list(reversed(chain))
    if [v.get_name() for v in originals] != [
        "M_teeth_unified",
        "MI_teeth_unified",
        "MI_teeth_unified_MH_preset",
        "MI_Teeth_Baked",
    ]:
        raise ValueError("Unexpected dental material hierarchy")
    parent = None
    for reference in originals:
        path = SHAPE_FOLDER + "/" + reference.get_name()
        new = (
            ASSETS.load_asset(path)
            if ASSETS.does_asset_exist(path)
            else ASSETS.duplicate_asset(reference.get_path_name().split(".")[0], path)
        )
        required(new, path)
        if parent is None:
            bind_thickness(new, field)
            project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
            lighting = runpy.run_path(str(project / "scripts" / "studio_tongue_light.py"))
            lighting["bind"](new)
            dental = runpy.run_path(str(project / "scripts" / "studio_dental_light.py"))
            dental["bind"](new)
        else:
            EDIT.set_material_instance_parent(new, parent)
            if reference == original:
                for k, v in imported.items():
                    EDIT.set_material_instance_texture_parameter_value(new, k, v)
            EDIT.update_material_instance(new)
        required(ASSETS.save_loaded_asset(new, False), path)
        parent = new
    for k, v in imported.items():
        if EDIT.get_material_instance_texture_parameter_value(parent, k) != v:
            raise RuntimeError("Unbound surface map " + k)
    return parent


def apply_to_host():
    return build_shape_material(import_surface_textures())


if __name__ == "__main__":
    apply_to_host()
