"""Bind the host's anterior lingual fold to its existing tongue and mandible joints."""

import heapq
import math

import unreal


FACE = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host/Face/SKM_MHC_EastAsian_Host_FaceMesh"
JAW = "FACIAL_C_TeethLower"
VENTRAL = "FACIAL_C_TongueLower3"
TIP = "FACIAL_C_Tongue4"
METADATA_TAG = "StudioLingualFloor"
RECIPE = "2:lingual-floor"
# Native neutral face coordinates and distances are in centimetres.
ANCHOR = (-0.00791, 7.69058, 148.13826)
RADIUS = 1.30
LATERAL_WIDTH = 0.43


def source_mesh(face, lod):
    mesh = unreal.DynamicMesh()
    read_lod = unreal.GeometryScriptMeshReadLOD(
        lod_type=unreal.GeometryScriptLODType.SOURCE_MODEL, lod_index=lod
    )
    _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
        face, mesh, unreal.GeometryScriptCopyMeshFromAssetOptions(), read_lod
    )
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError(f"Cannot read the studio face at LOD {lod}")
    return mesh


def falloff(distance, start, end):
    fraction = max(0.0, min(1.0, (distance - start) / (end - start)))
    return 1 - fraction * fraction * (3 - 2 * fraction)


def patch_vertices(mesh):
    """Measure along connected tissue, welding split UV vertices in neutral space."""
    positions = mesh.get_all_vertex_positions(False)[1].convert_vector_list_to_array()
    point_at_vertex = {}
    vertices_at_point = {}
    for vertex, position in enumerate(positions):
        point = (round(position.x, 5), round(position.y, 5), round(position.z, 5))
        if math.dist(point, ANCHOR) <= RADIUS + 0.04:
            point_at_vertex[vertex] = point
            vertices_at_point.setdefault(point, []).append(vertex)
    if not vertices_at_point:
        raise ValueError("Missing anterior tongue-floor junction")
    center = min(vertices_at_point, key=lambda p: math.dist(p, ANCHOR))
    if math.dist(center, ANCHOR) > 0.025:
        raise ValueError("The studio face does not match the calibrated tongue-floor junction")

    neighbors = {point: set() for point in vertices_at_point}
    for tri in mesh.get_all_triangle_indices(False)[1].convert_triangle_list_to_array():
        for i, j in ((tri.x, tri.y), (tri.y, tri.z), (tri.z, tri.x)):
            a, b = point_at_vertex.get(i), point_at_vertex.get(j)
            if a is not None and b is not None and a != b:
                neighbors[a].add(b)
                neighbors[b].add(a)

    distances = {center: 0.0}
    pending = [(0.0, center)]
    while pending:
        traveled, point = heapq.heappop(pending)
        if traveled > distances[point]:
            continue
        for neighbor in neighbors[point]:
            distance = traveled + math.dist(point, neighbor)
            if distance < RADIUS and distance < distances.get(neighbor, math.inf):
                distances[neighbor] = distance
                heapq.heappush(pending, (distance, neighbor))

    weights = {}
    for point, distance in distances.items():
        lateral = abs(point[0] - center[0])
        weight = falloff(distance, 0.07, RADIUS) * math.exp(-0.5 * (lateral / LATERAL_WIDTH) ** 2)
        # Keep the anterior gingival attachment and the outer floor with the lower jaw.
        weight *= falloff(point[1] - center[1], 0.60, 0.95) * falloff(lateral, 0.60, 0.90)
        for vertex in vertices_at_point[point]:
            weights[vertex] = weight
    return weights, vertices_at_point[center]


def rebind(mesh, lod):
    bones = {str(b.name): b.index for b in mesh.get_all_bones_info()[1]}
    jaw = bones[JAW]
    # RigLogic reduces the ventral detail joint at distance. The two surviving
    # joints reproduce the vertical stroke with less forward drag at those LODs.
    if lod == 0:
        support, transfer_gain, tip_fraction = bones[VENTRAL], 0.46, 0.15
    else:
        support, transfer_gain, tip_fraction = bones["FACIAL_C_Tongue2"], 0.85, 0.175 / 0.85
    tip = bones[TIP]
    field, center = patch_vertices(mesh)
    edits = 0
    for vertex, influence in field.items():
        _, current, valid = mesh.get_vertex_bone_weights(vertex)
        if not valid:
            raise ValueError(f"Missing weights on LOD {lod}, vertex {vertex}")
        weights = {entry.bone_index: entry.weight for entry in current}
        mandibular_weight = weights.get(jaw, 0.0)
        if vertex in center and not 0.85 < mandibular_weight < 0.98:
            raise ValueError(f"Unexpected native binding at the junction on LOD {lod}")
        transfer = transfer_gain * influence * mandibular_weight
        if transfer < 0.001:
            continue
        weights[jaw] -= transfer
        weights[support] = weights.get(support, 0.0) + (1 - tip_fraction) * transfer
        weights[tip] = weights.get(tip, 0.0) + tip_fraction * transfer
        if abs(sum(weights.values()) - 1.0) > 0.0001 or min(weights.values()) < 0.0:
            raise ValueError(f"Invalid weights on LOD {lod}, vertex {vertex}")
        entries = [unreal.GeometryScriptBoneWeight(bone_index=b, weight=w) for b, w in sorted(weights.items())]
        _, ok = mesh.set_vertex_bone_weights(vertex, entries)
        if not ok:
            raise RuntimeError(f"Cannot bind LOD {lod}, vertex {vertex}")
        edits += 1
    if not edits:
        raise ValueError(f"No oral-floor weights changed on LOD {lod}")
    return edits


def write_profile(mesh, face, lod, defer):
    options = unreal.GeometryScriptCopySkinWeightProfileToAssetOptions(
        emit_transaction=False, defer_mesh_post_edit_change=defer
    )
    _, outcome = unreal.GeometryScript_AssetUtils.copy_skin_weight_profile_to_skeletal_mesh(
        mesh, face, "", "", options, unreal.GeometryScriptMeshWriteLOD(lod_index=lod)
    )
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError(f"Cannot write the studio face weights at LOD {lod}")


def rebuild():
    assets = unreal.EditorAssetLibrary
    face = assets.load_asset(FACE)
    if not face:
        raise ValueError(f"Missing studio face {FACE}")
    existing = assets.get_metadata_tag(face, METADATA_TAG)
    if existing == RECIPE:
        return {}
    if existing:
        raise ValueError(f"Unexpected oral-floor recipe {existing!r} on the source face")
    originals, changed, counts = {}, {}, {}
    for lod in (0, 1, 2):
        originals[lod] = source_mesh(face, lod)
        changed[lod] = source_mesh(face, lod)
        counts[lod] = rebind(changed[lod], lod)

    attempted = []
    try:
        for lod, mesh in changed.items():
            attempted.append(lod)
            write_profile(mesh, face, lod, defer=lod != 2)
        assets.set_metadata_tag(face, METADATA_TAG, RECIPE)
        if not assets.save_loaded_asset(face, False):
            raise RuntimeError("Cannot save the studio face")
    except Exception:
        for lod in attempted:
            write_profile(originals[lod], face, lod, defer=lod != attempted[-1])
        assets.remove_metadata_tag(face, METADATA_TAG)
        if not assets.save_loaded_asset(face, False):
            raise RuntimeError("Cannot restore the studio face's original skin weights")
        raise
    return counts


if __name__ == "__main__":
    print(rebuild())
