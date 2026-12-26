"""Train an actor-specific multiscale skin decoder against a synthetic elastic geometry target."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.detail_graph import DetailDecoder, LocalSkinDecoder, build_graph, control_features, file_sha, geometry_signature, interpolation_map, on_curve, project_contacts


def get_glb_geometry(path, mesh_name, morph_names=None):
    content = path.read_bytes()
    json_size = struct.unpack_from("<I", content, 12)[0]
    doc = json.loads(content[20:20 + json_size])
    payload = memoryview(content)[28 + json_size:]
    candidates = [n["mesh"] for n in doc["nodes"] if n.get("name") == mesh_name and "mesh" in n]
    candidates += [i for i, mesh in enumerate(doc["meshes"]) if mesh.get("name") == mesh_name]
    if not candidates:
        raise ValueError(f"{mesh_name} absent from {path}")
    primitives = doc["meshes"][candidates[0]]["primitives"]
    if len(primitives) != 1:
        raise ValueError("Expected one stable skin primitive")
    prim = primitives[0]

    types = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}
    def read_view(item, scalar_type, count, width):
        view = doc["bufferViews"][item["bufferView"]]
        dtype = np.dtype(types[scalar_type])
        return np.ndarray((count, width), dtype, payload, view.get("byteOffset", 0) + item.get("byteOffset", 0),
                          (view.get("byteStride", width * dtype.itemsize), dtype.itemsize)).copy()
    def read(index, width):
        acc = doc["accessors"][index]
        if "bufferView" in acc:
            result = read_view(acc, acc["componentType"], acc["count"], width)
        else:
            result = np.zeros((acc["count"], width), types[acc["componentType"]])
        if "sparse" in acc:
            spec = acc["sparse"]
            ids = read_view(spec["indices"], spec["indices"]["componentType"], spec["count"], 1).ravel()
            result[ids] = read_view(spec["values"], acc["componentType"], spec["count"], width)
        return result
    geometry = read(prim["attributes"]["POSITION"], 3), read(prim["indices"], 1).reshape(-1, 3)
    if morph_names is None:
        return geometry
    names = doc["meshes"][candidates[0]]["extras"]["targetNames"]
    morphs = np.stack([read(prim["targets"][names.index(n)]["POSITION"], 3) for n in morph_names])
    return (*geometry, morphs)


def verified_source_signature(options, face):
    mesh, tris, morphs = get_glb_geometry(options.asset, options.mesh, face)
    with np.load(options.source, allow_pickle=False) as source:
        if not (np.array_equal(source["vertices"], mesh) and np.array_equal(source["triangles"], tris)
                and np.array_equal(source["morphs"], morphs)):
            raise ValueError("GLB and training source disagree on skin vertices, triangles or morph displacement")
    return geometry_signature(mesh, tris)


def draw_splits(face, seed, n_train, n_val, n_test):
    """A support is the exact set of simultaneously active channels, independent of amplitude."""
    rng = np.random.default_rng(seed)
    ids = np.arange(len(face))
    eyes = np.array([i for i, n in enumerate(face) if n.startswith(("brow", "eye", "cheek"))])
    mouth = np.setdiff1d(ids, eyes)
    close, jaw = face.index("mouthClose"), face.index("jawOpen")
    def rig_support(combo):
        # This rig defines mouthClose as a corrective for an opened jaw.
        return tuple(sorted(set(combo) | ({jaw} if close in combo else set())))
    single = [rig_support((int(i),)) for i in ids]
    supports = set(single)
    def allocate(amount):
        result = []
        while len(result) < amount:
            region = (eyes, mouth, ids)[rng.integers(3)]
            combo = rig_support(rng.choice(region, int(rng.integers(2, 7)), replace=False).tolist())
            if combo not in supports:
                result.append(combo)
                supports.add(combo)
        return result

    groups = [single + allocate(n_train), allocate(n_val), allocate(n_test)]
    splits = []
    for split_id, combinations in enumerate(groups):
        now, before, times = [], [], []
        for combo in combinations:
            count = 6 if split_id == 0 else 5
            for j in range(count):
                row = np.zeros(len(face), dtype="f")
                row[list(combo)] = rng.uniform(.035, 1, len(combo))
                if j == 0:
                    row[combo[rng.integers(len(combo))]] = 1
                if close in combo:
                    row[jaw] = max(row[jaw], .95 * row[close])
                delta = rng.normal(0, .085, len(combo))
                previous = row.copy()
                previous[list(combo)] = np.clip(previous[list(combo)] + delta, 0, 1)
                if close in combo:
                    previous[jaw] = max(previous[jaw], .95 * previous[close])
                now.append(row)
                before.append(previous)
                times.append([1 / rng.uniform(23, 60)])
        splits.append(tuple(np.asarray(v, dtype="f") for v in (now, before, times)))
    return splits, [[list(s) for s in group] for group in groups]


def synthetic_target(graph, current, previous, dt):
    """Corrective displacement relative to the shipped linear morphs, in metres.

    This engineering prior is generated from combined morph amplitude, spatial variation of
    the linear displacement, and a short velocity-dependent elastic lag. It has no
    measured human strain, tissue material constants, emotion or actor-specific motion labels.
    """
    targets = []
    xyz = graph.normals[None]
    for start in range(0, len(current), 64):
        c, p, step = (x[start:start + 64] for x in (current, previous, dt))
        move = (c @ graph.morphs.reshape(len(c[0]), -1)).reshape(len(c), -1, 3)
        rate = np.clip((c - p) / (np.clip(step, 1 / 120, .25) * 30), -.5, .5)
        velocity = (rate @ graph.morphs.reshape(len(c[0]), -1)).reshape(move.shape)
        neighbour = (graph.adjacency @ move.transpose(1, 0, 2).reshape(len(graph.positions), -1))
        neighbour = neighbour.reshape(len(graph.positions), len(c), 3).transpose(1, 0, 2)
        normal_move = (move * xyz).sum(2, keepdims=True)
        tangent = move - normal_move * xyz
        amplitude = np.linalg.norm(move, axis=2, keepdims=True)
        tangent_length = np.linalg.norm(tangent, axis=2, keepdims=True)
        gradient = move - neighbour
        gradient_size = np.linalg.norm(gradient, axis=2, keepdims=True)
        load = amplitude / (amplitude + graph.span * .073)
        bulge = .12 * tangent_length ** 2 / (graph.span * .10 + tangent_length)
        bulge += .065 * gradient_size ** 2 / (graph.span * .022 + gradient_size)
        target = -.23 * tangent * load - .19 * gradient * load + xyz * bulge
        target -= .105 * velocity * (.25 + .75 * load)
        targets.append(target * graph.envelope[None, :, None])
    return np.concatenate(targets).astype("f")


def fit(graph, splits, labels, rank, epochs, seed):
    torch.manual_seed(seed)
    c, p, dt = (torch.from_numpy(a) for a in splits[0])
    y = torch.from_numpy(labels[0] * 1000)
    val_data = tuple(torch.from_numpy(a) for a in splits[1])
    val_y = torch.from_numpy(labels[1] * 1000)
    n = len(graph.positions)
    _, _, v = torch.pca_lowrank(y.flatten(1), q=min(rank + 7, len(c)), center=False, niter=4)
    v = v[:, :rank]
    seed_basis = (v.T * np.sqrt(n)).reshape(rank, n, 3).numpy()
    model = DetailDecoder(graph, seed_basis)
    feature = control_features(c, p, dt)
    coeff = y.flatten(1) @ v / np.sqrt(n)
    ridge = torch.eye(feature.shape[1]) * .008
    init = torch.linalg.solve(feature.T @ feature + ridge, feature.T @ coeff)
    with torch.no_grad():
        model.skip.weight.copy_(init.T)
        model.decode.weight.zero_()
    optimizer = torch.optim.AdamW([
        {"params": [model.seed, *model.fine_kernel.parameters(), *model.coarse_kernel.parameters()], "lr": .0008},
        {"params": [*model.skip.parameters(), *model.encode.parameters(), *model.decode.parameters()], "lr": .002},
    ], weight_decay=1e-5)
    rng = torch.Generator().manual_seed(seed + 11)
    best_state, best_error, best_epoch = None, np.inf, -1
    validation = []
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(c), generator=rng).split(80):
            prediction = model(c[idx], p[idx], dt[idx])
            loss = (prediction - y[idx]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            metric = float((model(*val_data) - val_y).square().mean().sqrt())
        validation.append(metric)
        if metric < best_error:
            best_state = {k: value.detach().clone() for k, value in model.named_parameters()}
            best_error, best_epoch = metric, epoch + 1
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{epochs} validation component RMSE {metric:.6f} mm", flush=True)
    with torch.no_grad():
        for k, param in model.named_parameters():
            param.copy_(best_state[k])
    model.eval()
    return model, best_epoch, validation


class BinaryWriter:
    def __init__(self):
        self.data = bytearray()
        self.layout = {}

    def put(self, name, value, dtype="<f4"):
        array = np.ascontiguousarray(value, dtype=dtype)
        self.data.extend(bytes(-len(self.data) % 4))
        self.layout[name] = dict(byteOffset=len(self.data), length=array.size, shape=list(array.shape),
                                 type={"<f4": "f32", "<u4": "u32", "<u2": "u16"}[dtype])
        self.data.extend(array.tobytes())


def publish_bytes(path, content):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def export_model(graph, model, face, options, sha):
    out = options.out
    out.mkdir(parents=True, exist_ok=True)
    pack = BinaryWriter()
    with torch.no_grad():
        # Matrices are output-major. Basis values are in metres, folded after training
        # from the learned fine and pooled coarse messages for this fixed actor.
        pack.put("basis", model.spatial_basis().permute(1, 2, 0).numpy() * .001)
        for k in ("skip", "encode", "decode"):
            pack.put(k, getattr(model, k).weight.numpy())
    pack.put("guideVertexIds", graph.guide_vertices, "<u4")
    pack.put("renderIds", graph.render_indices, "<u4")
    pack.put("renderGuides", graph.render_guides, "<u2")
    pack.put("renderWeights", graph.render_weights)
    pack.put("renderFade", graph.render_fade)
    a, b = graph.upper, graph.lower
    pack.put("contactUpper", a, "<u2")
    pack.put("contactLower", b, "<u2")
    pack.put("contactChannels", graph.contact_channel, "<u2")
    pack.put("gapRest", graph.positions[a, 1] - graph.positions[b, 1])
    pack.put("gapMorph", (graph.morphs[:, a, 1] - graph.morphs[:, b, 1]).T)
    pack.put("contactField", graph.contact_fields)
    axis = graph.contact_depth_axes
    pack.put("depthAxis", axis)
    pack.put("depthRest", ((graph.positions[a] - graph.positions[b]) * axis).sum(1))
    pack.put("depthMorph", ((graph.morphs[:, a] - graph.morphs[:, b]) * axis).sum(2).T)
    rim_ids = np.column_stack((a,b))
    pack.put("rimRest", graph.positions[rim_ids])
    pack.put("rimMorph", graph.morphs[:, rim_ids].transpose(1, 2, 3, 0))
    weight_hash = hashlib.sha256(pack.data).hexdigest()
    manifest = dict(schema="actor.detail-graph.v1", mesh=options.mesh, asset=options.asset.name, channels=face,
                    assetSha256=sha, geometryFNV32=graph.signature, vertexCount=graph.vertex_count,
                    indexCount=graph.index_count, nodeCount=len(graph.positions), coarseCount=graph.coarse_count,
                    rank=model.rank, hidden=model.encode.out_features, unit="metre", weights="weights.bin",
                    weightsSha256=weight_hash, byteLength=len(pack.data), arrays=pack.layout)
    publish_bytes(out / "weights.bin", pack.data)
    publish_bytes(out / "model.json", json.dumps(manifest, indent=2).encode())
    np.savez_compressed(out / "trainable.npz", **{k: p.detach().numpy() for k, p in model.named_parameters()})
    fine = graph.adjacency.tocoo()
    coarse = graph.coarse.tocoo()
    np.savez_compressed(out / "topology.npz", guide_vertex_ids=graph.guide_vertices, xyz=graph.positions,
                        fine_edges=np.column_stack((fine.row, fine.col)), fine_weights=fine.data,
                        fine_to_coarse=graph.coarse_owner, coarse_edges=np.column_stack((coarse.row, coarse.col)),
                        coarse_weights=coarse.data, contact_upper=a, contact_lower=b,
                        contact_channels=graph.contact_channel, contact_depth_axes=graph.contact_depth_axes)
    return manifest


def metrics(pred, target):
    distances = np.linalg.norm(pred - target, axis=2) * 1000
    return dict(vectorRMSE_mm=float(np.sqrt((distances ** 2).mean())),
                p95_mm=float(np.percentile(distances, 95)), max_mm=float(distances.max()))


def plot_motion(path, graph, face, peak_delta, frame, fps, lip_controls, lip_residual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.font_manager import FontProperties
    family = "DejaVu Sans"
    system_font = Path("C:/Windows/Fonts/msyh.ttc")
    if system_font.exists():
        family = FontProperties(fname=system_font).get_name()
    with plt.rc_context({"font.family": family, "axes.unicode_minus": False, "font.size": 10}):
        fig, (ax, detail) = plt.subplots(1, 2, figsize=(10.7, 5.0), gridspec_kw={"width_ratios": [1.28, 1]},
                                         layout="constrained")
        xy = graph.positions[:, :2] * 1000
        xy -= (xy.min(0) + xy.max(0)) * .5
        row, col = graph.adjacency.nonzero()
        upper = row < col
        ax.add_collection(LineCollection(np.stack((xy[row[upper]], xy[col[upper]]), axis=1),
                                        colors="#bac6cd", linewidths=.35, zorder=0))
        d = np.linalg.norm(peak_delta, axis=1) * 1000
        points = ax.scatter(xy[:, 0], xy[:, 1], c=d, s=12, cmap="viridis", vmin=0, vmax=max(.1, d.max()))
        ax.set_aspect("equal")
        ax.set_title(f"语音样片 {frame/fps:.2f} 秒时的局部位移")
        ax.set(xlabel="局部横向位置（毫米）", ylabel="局部纵向位置（毫米）")
        colorbar = fig.colorbar(points, ax=ax, orientation="horizontal", shrink=.75, pad=.12)
        colorbar.set_label("引导点的三维位移量（毫米）")
        mask = graph.contact_channel == face.index("mouthClose")
        u, l = graph.upper[mask], graph.lower[mask]
        base = graph.positions + np.einsum("c,cnd->nd", lip_controls, graph.morphs)
        out = base + lip_residual
        origin = graph.positions[np.r_[u, l]].mean(0)
        for tissue, ids, marker in (("上唇", u, "o"), ("下唇", l, "v")):
            for method, values, color, style in (("线性", base, "#a75b35", "--"), ("图与接触", out, "#126575", "-")):
                coord = (values[ids] - origin) * 1000
                detail.plot(coord[:, 0], coord[:, 1], style, color=color, marker=marker, markersize=4,
                            linewidth=1.6, label=f"{method} · {tissue}")
        detail.set_title("张颌闭唇测试的上下唇缘")
        detail.set(xlabel="相对嘴部中心的横向位置（毫米）", ylabel="相对嘴部中心的高度（毫米）")
        detail.grid(axis="y", color="#e0e5e8", linewidth=.7)
        detail.legend(loc="best", frameon=False, fontsize=9)
        for axis in (ax, detail):
            axis.spines[["top", "right"]].set_visible(False)
        fig.savefig(path, dpi=155, facecolor="white")
        plt.close(fig)


def release_speech(path, channel_count):
    """Read one spoken turn from a measured 60 Hz studio session at training cadence."""
    if not path:
        raise ValueError("Set ACTOR_CONTROL_TRACK to reactive/frames.json from the current session check")
    track = json.loads(Path(path).read_bytes())
    spoken = []
    for frame in track:
        clock = frame["clock"]
        if clock["stage"] != "speaking":
            if spoken:
                break
            continue
        if not spoken:
            start, utterance = frame["seq"], clock["utterance_id"]
        i = len(spoken)
        if (frame["seq"] != start + i or clock["utterance_id"] != utterance
                or clock["sample_index"] != 400*i or clock["sample_rate"] != 24000):
            raise ValueError("Discontinuous BioFrame speech sample")
        spoken.append(frame["l2_face"])
    rows = np.asarray(spoken, dtype="f")
    if (len(rows) < 6 or rows.shape != (len(spoken), channel_count)
            or not np.isfinite(rows).all() or rows.min() < 0 or rows.max() > 1):
        raise ValueError("Missing or invalid face controls")
    return rows[::2].copy(), utterance


def run(options):
    started = time.perf_counter()
    face = json.loads((ROOT / "assets/rig.json").read_text(encoding="utf8"))["face"]
    torch.set_num_threads(options.threads)
    controls = os.getenv("ACTOR_CONTROL_TRACK")
    rows, utterance = release_speech(controls, len(face))
    fps = 30.
    source_sha, sha = file_sha(options.source), file_sha(options.asset)
    graph = build_graph(options.source, face, options.nodes)
    if graph.signature != verified_source_signature(options, face):
        raise ValueError("GLB skin and graph source have different vertex/triangle ordering")
    print(f"{len(graph.positions)} fine / {graph.coarse_count} coarse / {len(graph.upper)} contact pairs", flush=True)
    splits, combos = draw_splits(face, options.seed, options.train_groups, 48, 56)
    data = [synthetic_target(graph, *sample) for sample in splits]
    training_start = time.perf_counter()
    model, epoch, learning = fit(graph, splits, data, options.rank, options.epochs, options.seed)
    trained = time.perf_counter()
    if source_sha != file_sha(options.source) or sha != file_sha(options.asset):
        raise RuntimeError("Graph source or GLB changed during training; rerun with the completed source pair")
    manifest = export_model(graph, model, face, options, sha)
    current, previous, dt = splits[-1]
    with torch.inference_mode():
        args = tuple(torch.from_numpy(x) for x in splits[-1])
        predicted = model(*args).numpy() * .001
        # Browser weights use the exact contracted graph basis.
        basis = model.spatial_basis().contiguous().flatten(1)
        t0 = time.perf_counter()
        for _ in range(300):
            (model.coefficients(*(x[:1] for x in args)) @ basis)
        cpu_ms = (time.perf_counter() - t0) * 1000 / 300
    target = project_contacts(graph, current, data[-1])
    neutral = np.zeros_like(target)
    constrained_only = project_contacts(graph, current, neutral)
    result = project_contacts(graph, current, predicted)
    report = {
        "schema": "actor.detail-graph-evaluation.v1", "source": os.path.relpath(options.source, ROOT),
        "sourceSha256": source_sha, "asset": os.path.relpath(options.asset, ROOT), "assetSha256": sha,
        "labels": "Synthetic strain, geometric curvature and one-step elastic lag from the actual mesh/morphs. No captured local tissue displacement, material parameters or emotion labels.",
        "split": "Disjoint exact active-channel sets; amplitudes and previous states sampled within each set. Validation selects epoch. Test unused until export.",
        "seed": options.seed, "frames": [len(x[0]) for x in splits], "groups": [len(s) for s in combos],
        "overlapGroups": len(set(map(tuple, combos[0])) & set(map(tuple, combos[2]))),
        "fineNodes": len(graph.positions), "coarseNodes": graph.coarse_count, "renderVerticesAffected": len(graph.render_indices),
        "skinVertices": graph.vertex_count, "fineDirectedEdges": graph.adjacency.nnz, "coarseDirectedEdges": graph.coarse.nnz,
        "rank": model.rank, "parameters": sum(p.numel() for p in model.parameters()), "selectedEpoch": epoch,
        "bestValidationComponentRMSE_mm": min(learning), "contactPairs": len(graph.upper),
        "contactPairsPerChannel": {face[i]: int((graph.contact_channel == i).sum()) for i in np.unique(graph.contact_channel)},
        "linearMorphBaseline": metrics(neutral, target), "linearMorphPlusSameContact": metrics(constrained_only, target),
        "trainedGraphRawVsRawSynthetic": metrics(predicted, data[-1]), "trainedGraphPlusContact": metrics(result, target),
        "rawSyntheticRmsMm": metrics(neutral, data[-1])["vectorRMSE_mm"], "weightsBytes": manifest["byteLength"],
        "pythonFoldedCpuMsPerFrame": cpu_ms, "cpuThreads": options.threads, "trainingSeconds": trained - training_start,
        "totalSecondsBeforeBrowser": time.perf_counter() - started,
    }
    _, singular, right = np.linalg.svd(graph.morphs.reshape(len(face), -1), full_matrices=False)
    right = right[singular > singular.max() * 1e-5]
    flat = predicted.reshape(len(current), -1)
    outside = flat - (flat @ right.T) @ right
    report["rawResidualNormFractionOutsideLinearMorphSpan"] = float(np.linalg.norm(outside) / np.linalg.norm(flat))
    with torch.inference_mode():
        basis_seed = model.seed.reshape(len(graph.positions), model.rank, 3).permute(1, 0, 2).flatten(1)
        no_messages = (model.coefficients(*args) @ basis_seed).reshape(len(current), -1, 3).numpy() * .001
    report["fittedFineCoarseMessagesContributionRmsMm"] = metrics(no_messages, predicted)["vectorRMSE_mm"]
    # Synthetic full closures evaluated separately from average errors.
    closures = np.zeros((3, len(face)), dtype="f")
    for row, name in zip(closures, ("eyeBlinkLeft", "eyeBlinkRight", "mouthClose")):
        row[face.index(name)] = 1
        if name == "mouthClose":
            row[face.index("jawOpen")] = 1
    with torch.inference_mode():
        cc = torch.from_numpy(closures)
        y = model(cc, cc, torch.full((3, 1), 1/30)).numpy() * .001
    out = project_contacts(graph, closures, y)
    a, b = graph.upper, graph.lower
    gap0 = graph.positions[a, 1] - graph.positions[b, 1]
    linear = gap0 + closures @ (graph.morphs[:, a, 1] - graph.morphs[:, b, 1])
    after = linear + out[:, a, 1] - out[:, b, 1]
    base_3d = graph.positions[a] - graph.positions[b] + np.einsum("ic,cpd->ipd", closures, graph.morphs[:, a] - graph.morphs[:, b])
    after_3d = base_3d + out[:, a] - out[:, b]
    before_depth = (base_3d * graph.contact_depth_axes).sum(2)
    after_depth = (after_3d * graph.contact_depth_axes).sum(2)
    report["fullClosure"] = {}
    for i, name in enumerate(("eyeBlinkLeft", "eyeBlinkRight", "mouthClose")):
        mask = graph.contact_channel == face.index(name)
        if mask.any():
            report["fullClosure"][name] = dict(alsoActive=["jawOpen"] if name == "mouthClose" else [],
                                               linearMaxGapMm=float(linear[i, mask].max() * 1000),
                                               correctedMaxGapMm=float(after[i, mask].max() * 1000),
                                               correctedMinGapMm=float(after[i, mask].min() * 1000),
                                               linearMaxNormalPlaneGapMm=float(np.hypot(linear[i,mask], before_depth[i,mask]).max()*1000),
                                               correctedMaxNormalPlaneGapMm=float(np.hypot(after[i,mask], after_depth[i,mask]).max()*1000))
            # Independent continuous-curve check at every knot in the overlapping horizontal span.
            baseline_pos = graph.positions + np.einsum("c,cnd->nd", closures[i], graph.morphs)
            for label, pose in (("linear", baseline_pos), ("corrected", baseline_pos + out[i])):
                u, l = pose[a[mask]], pose[b[mask]]
                xs = np.unique(np.r_[u[:,0], l[:,0]])
                xs = xs[(xs >= max(u[:,0].min(), l[:,0].min())) & (xs <= min(u[:,0].max(), l[:,0].max()))]
                diff = on_curve(u[:,1:], interpolation_map(u[:,0], xs)) - on_curve(l[:,1:], interpolation_map(l[:,0], xs))
                report["fullClosure"][name][label+"ContinuousRimMaxGapMm"] = float(np.linalg.norm(diff,axis=1).max()*1000)
                report["fullClosure"][name][label+"ContinuousRimMinVerticalMm"] = float(diff[:,0].min()*1000)
    prev = np.r_[rows[:1], rows[:-1]]
    with torch.inference_mode():
        ys = model(torch.from_numpy(rows), torch.from_numpy(prev), torch.full((len(rows), 1), 1/fps)).numpy() * .001
    sample_result = project_contacts(graph, rows, ys)
    displ = np.linalg.norm(sample_result, axis=2) * 1000
    sample_index = int(np.argmax(displ.max(1)))
    report["speechPlayback"] = dict(source="BioFrame", controlSHA256=file_sha(Path(controls)), utterance=utterance,
                                    frames=len(rows), fps=fps, peakFrame=sample_index,
                                    rmsMm=float(np.sqrt((displ ** 2).mean())), p95Mm=float(np.percentile(displ, 95)),
                                    peakMm=float(displ.max()), rawLearnedRmsMm=float(np.sqrt((ys ** 2).sum(2).mean()) * 1000),
                                    nodesAbove005mmAtPeak=int((displ[sample_index] > .05).sum()),
                                    guideAtPeak=int(np.argmax(displ[sample_index])))
    fine_rows = np.empty((len(rows) * 2 - 1, len(face)), dtype="f")
    fine_rows[::2], fine_rows[1::2] = rows, (rows[1:] + rows[:-1]) * .5
    fine_prev = np.r_[fine_rows[:1], fine_rows[:-1]]
    fine_dt = np.full((len(fine_rows), 1), 1 / (2 * fps), dtype="f")
    with torch.inference_mode():
        fine_raw = model(*(torch.from_numpy(a) for a in (fine_rows, fine_prev, fine_dt))).numpy() * .001
    fine_result = project_contacts(graph, fine_rows, fine_raw)
    frame_steps = np.linalg.norm(np.diff(fine_result, axis=0), axis=2) * 1000
    second_diff = np.linalg.norm(np.diff(fine_result, n=2, axis=0), axis=2) * 1000
    fine_target = project_contacts(graph, fine_rows, synthetic_target(graph, fine_rows, fine_prev, fine_dt))
    report["speechPlayback"]["interpolated"] = {
        "fps": 2 * fps, "frames": len(fine_rows),
        "stepP95Mm": float(np.percentile(frame_steps, 95)), "stepMaxMm": float(frame_steps.max()),
        "secondDifferenceP95Mm": float(np.percentile(second_diff, 95)), "secondDifferenceMaxMm": float(second_diff.max()),
        "vsSyntheticTargetOnSpeechControls": metrics(fine_result, fine_target),
        "maxContactCorrectionMm": float(np.linalg.norm(fine_result-fine_raw, axis=2).max() * 1000),
        "label": "Studio sample controls at playback time, linearly interpolated; synthetic tissue reference only.",
    }
    options.report.parent.mkdir(parents=True, exist_ok=True)
    options.cache.mkdir(parents=True, exist_ok=True)
    (options.cache / "split-groups.json").write_text(json.dumps(combos), encoding="utf8")
    (options.cache / "validation.json").write_text(json.dumps(learning), encoding="utf8")
    check_idx = [0, sample_index, len(rows) - 1]
    with torch.inference_mode():
        zero = torch.zeros((1, len(face)))
        neutral_max = float(model(zero, zero, torch.tensor([[1 / 30]])).abs().max())
    tags = check_idx + ["left blink", "right blink", "jaw open with lip closure"]
    parity = dict(frames=tags, fps=fps, current=np.concatenate((rows[check_idx], closures)).tolist(),
                  previous=np.concatenate((prev[check_idx], closures)).tolist(),
                  delta=np.concatenate((sample_result[check_idx], out)).tolist(), neutralMax=neutral_max)
    (options.cache / "parity.json").write_text(json.dumps(parity, separators=(",", ":")), encoding="utf8")
    runtime = LocalSkinDecoder(options.out)
    checked = [runtime.decode(c, previous=p, dt=1/fps) for c, p in zip(parity["current"], parity["previous"])]
    report["numpyRuntimeParityMaxMetres"] = float(np.abs(np.asarray(checked) - parity["delta"]).max())
    if report["numpyRuntimeParityMaxMetres"] > 1e-6:
        raise ValueError("Exported Python runtime differs from PyTorch model")
    publish_bytes(options.report, json.dumps(report, indent=2).encode())
    plot_motion(options.report.with_name(options.report.stem + "-motion.png"), graph, face, sample_result[sample_index],
                sample_index, fps, closures[-1], out[-1])
    print(json.dumps({k: report[k] for k in ("linearMorphBaseline", "linearMorphPlusSameContact", "trainedGraphPlusContact", "speechPlayback", "trainingSeconds")}, indent=2))


def refresh_asset(options):
    manifest_path = options.out / "model.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    report = json.loads(options.report.read_text(encoding="utf8"))
    source_hash, asset_hash = file_sha(options.source), file_sha(options.asset)
    if file_sha(options.out / manifest["weights"]) != manifest["weightsSha256"]:
        raise ValueError("Compiled graph weights differ from their manifest")
    if source_hash != report["sourceSha256"] or verified_source_signature(options, manifest["channels"]) != manifest["geometryFNV32"]:
        raise ValueError("The graph training inputs changed. Run training without --refresh-asset.")
    if source_hash != file_sha(options.source) or asset_hash != file_sha(options.asset):
        raise RuntimeError("The source changed during asset verification.")
    manifest["assetSha256"] = report["assetSha256"] = asset_hash
    report["assetBindingVerification"] = "All GLB skin positions, triangle indices and 51 named morph position arrays checked against the unchanged training source."
    publish_bytes(manifest_path, json.dumps(manifest, indent=2).encode())
    publish_bytes(options.report, json.dumps(report, indent=2).encode())
    print("Verified complete detailed skin and 51 morph arrays for GLB SHA-256", asset_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "assets/detail/graph-source.npz")
    parser.add_argument("--asset", type=Path, default=ROOT / "assets/detailed-actor.glb")
    parser.add_argument("--mesh", default="DH_Skin")
    parser.add_argument("--out", type=Path, default=ROOT / "assets/detail-graph")
    parser.add_argument("--report", type=Path, default=ROOT / "evidence/detail-graph.json")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/detail-graph")
    parser.add_argument("--nodes", type=int, default=640)
    parser.add_argument("--rank", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--train-groups", type=int, default=310)
    parser.add_argument("--seed", type=int, default=4171)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--refresh-asset", action="store_true", help="Verify unchanged skin, weights and source after a material-only GLB update")
    opt = parser.parse_args()
    for path_field in ("source", "asset", "out", "report", "cache"):
        setattr(opt, path_field, getattr(opt, path_field).resolve())
    with threadpool_limits(limits=opt.threads):
        if opt.refresh_asset:
            refresh_asset(opt)
        else:
            run(opt)
