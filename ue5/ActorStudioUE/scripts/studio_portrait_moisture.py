"""Build the studio's tear meniscus and scleral reflections in Unreal Editor."""

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
FOLDER = "/Game/BioHuman/Ocular/PortraitMoisture"
OPTICS = "/Game/BioHuman/Ocular/Materials/M_BioOcularMetaHuman"
TEAR_BASE = "/Game/BioHuman/MetaHumans/Common/Lookdev_UHM/Eye/Materials/M_eye_lacrimal_fluid_unified"
TEAR_HOST = (
    "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host/Face/Materials/MI_Face_LacrimalFluid"
)
OCULAR_MPC = "/Game/BioFrame/MPC_BioFrameOcular"
STRENGTH_PARAMETER = "Surface Moisture"
SURFACE_STRENGTH = 0.85
MENISCUS_OPACITY = 0.32
MENISCUS_ROUGHNESS = 0.17

SCLERA_REFLECTION = """
// Preserve the iris and reflect the studio from the curved, exposed sclera.
float scleraArea = smoothstep(1.02f * UvLimbusRadius, 1.38f * UvLimbusRadius, length(UV - 0.5f));
float3 filmNormal = normalize(VertexNormalWS);
float3 filmView = normalize(CameraVectorWS);
float cosView = saturate(dot(filmNormal, filmView));
float3 filmRay = reflect(-filmView, filmNormal);
float3 reflectedRoom = StudioReflectionCube.SampleLevel(StudioReflectionCubeSampler, filmRay, 4.25f).rgb;
float roomLuma = dot(reflectedRoom, float3(0.2126f, 0.7152f, 0.0722f));
float3 softReflection = reflectedRoom / (1.0f + roomLuma / 1.35f);
float filmFresnel = 0.023f + 0.13f * pow(1.0f - cosView, 3.0f);
float openSurface = 1.0f - smoothstep(0.44f, 0.94f, max(Closure, BlinkPulse));
float hydration = lerp(0.62f, 1.15f, saturate(TearFilm));
EmissiveCatchlight += softReflection * (SurfaceMoisture * scleraArea * filmFresnel * openSurface * hydration);
"""


def load(path):
    asset = ASSETS.load_asset(path)
    if asset is None:
        raise RuntimeError("Missing " + path)
    return asset


def copy_asset(source_path, asset_name):
    target = FOLDER + "/" + asset_name
    if ASSETS.does_asset_exist(target):
        return load(target)
    asset = ASSETS.duplicate_asset(source_path, target)
    if not asset or asset.get_path_name().split(".")[0] != target:
        raise RuntimeError("Could not create " + target)
    return asset


def new_node(mat, cls, x, y):
    node = EDIT.create_material_expression(mat, cls, x, y)
    if not node:
        raise RuntimeError(str(cls))
    return node


def connect(source, output_name, target, input_name):
    if not EDIT.connect_material_expressions(source, output_name, target, input_name):
        raise RuntimeError(
            f"Could not connect {source.get_name()}.{output_name} to {target.get_name()}.{input_name}"
        )


def save(asset):
    if not ASSETS.save_loaded_asset(asset, False):
        raise RuntimeError("Could not save " + asset.get_path_name())


def extend_globe(mat):
    nodes = EDIT.get_material_expressions(mat)
    (optic,) = [
        n
        for n in nodes
        if isinstance(n, unreal.MaterialExpressionCustom)
        and "EvaluateBioOcularMetaHuman(" in n.get_editor_property("code")
    ]
    code = optic.get_editor_property("code")
    controls = [
        n
        for n in nodes
        if isinstance(n, unreal.MaterialExpressionScalarParameter)
        and str(n.get_editor_property("parameter_name")) == STRENGTH_PARAMETER
    ]
    if "float scleraArea =" not in code:
        if controls or "RoughnessOut = roughVal;" not in code:
            raise RuntimeError("Unexpected ocular material graph")
        inputs = list(optic.get_editor_property("inputs"))
        pin = unreal.CustomInput()
        pin.set_editor_property("input_name", "SurfaceMoisture")
        inputs.append(pin)
        optic.set_editor_property("inputs", inputs)
        control = new_node(mat, unreal.MaterialExpressionScalarParameter, -950, 2340)
        control.set_editor_property("parameter_name", STRENGTH_PARAMETER)
        connect(control, "", optic, "SurfaceMoisture")
        optic.set_editor_property(
            "code",
            code.replace(
                "RoughnessOut = roughVal;",
                SCLERA_REFLECTION + "\nRoughnessOut = roughVal;",
            ),
        )
    else:
        (control,) = controls
    control.set_editor_property("default_value", SURFACE_STRENGTH)
    EDIT.recompile_material(mat)
    save(mat)


def collection_node(mat, param, x, y):
    node = new_node(mat, unreal.MaterialExpressionCollectionParameter, x, y)
    node.set_editor_property("collection", load(OCULAR_MPC))
    node.set_editor_property("parameter_name", param)
    return node


def extend_meniscus(mat):
    mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_ADDITIVE)
    roughness = EDIT.get_material_property_input_node(
        mat, unreal.MaterialProperty.MP_ROUGHNESS
    )
    if not isinstance(roughness, unreal.MaterialExpressionConstant):
        raise TypeError("Unexpected tear meniscus roughness")
    roughness.set_editor_property("r", MENISCUS_ROUGHNESS)
    opacity = EDIT.get_material_property_input_node(
        mat, unreal.MaterialProperty.MP_OPACITY
    )
    if not isinstance(opacity, unreal.MaterialExpressionMultiply):
        raise TypeError("Unexpected tear meniscus opacity")
    inputs = EDIT.get_inputs_for_material_expression(mat, opacity)
    if any(
        isinstance(n, unreal.MaterialExpressionCustom)
        and n.get_editor_property("description") == "Living tear margin"
        for n in inputs
        if n
    ):
        EDIT.recompile_material(mat)
        save(mat)
        return
    (index,) = [
        i
        for i, n in enumerate(inputs)
        if isinstance(n, unreal.MaterialExpressionScalarParameter)
        and str(n.get_editor_property("parameter_name")) == "Opacity"
    ]
    flow = new_node(mat, unreal.MaterialExpressionCustom, -620, 1100)
    flow.set_editor_property("description", "Living tear margin")
    pins = []
    for name in ("BaseOpacity", "Wetness", "Closure"):
        pin = unreal.CustomInput()
        pin.set_editor_property("input_name", name)
        pins.append(pin)
    flow.set_editor_property("inputs", pins)
    flow.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT1)
    flow.set_editor_property(
        "code",
        "return BaseOpacity * lerp(0.65f, 1.20f, saturate(Wetness)) * (1.0f - smoothstep(0.56f, 0.96f, Closure));",
    )
    connect(inputs[index], "", flow, "BaseOpacity")
    connect(collection_node(mat, "MeniscusWetness", -1090, 1180), "", flow, "Wetness")
    connect(collection_node(mat, "Closure", -1090, 1330), "", flow, "Closure")
    connect(flow, "", opacity, ("A", "B")[index])
    EDIT.recompile_material(mat)
    save(mat)


def build():
    eye = copy_asset(OPTICS, "M_BioOcularMetaHuman")
    extend_globe(eye)
    root = copy_asset(TEAR_BASE, "M_StudioTearMeniscus")
    extend_meniscus(root)
    endpoint = copy_asset(TEAR_HOST, "MI_Face_LacrimalFluid")
    EDIT.set_material_instance_parent(endpoint, root)
    for name, value in {
        "Opacity": MENISCUS_OPACITY,
        "FadeStart": 0.20,
        "FadeEnd": 0.50,
        "DepthOffset": 0.10,
        "Metallic": 1.0,
    }.items():
        EDIT.set_material_instance_scalar_parameter_value(endpoint, name, value)
    EDIT.update_material_instance(endpoint)
    save(endpoint)
    return eye, endpoint


if __name__ == "__main__":
    build()
