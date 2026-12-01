"""Local H3 eye-motion probes. Reading caches and fitting models only requires a CPU."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache/detail-h3'
OUT = ROOT / 'evidence/detail-h3'
PREPARED = ROOT / '.cache/h3-prepared'
TEACHER = ROOT / '.cache/teacher'
KEYS = [f'layer{layer:02}_step{step:02}' for layer in (11, 24, 36, 49) for step in (0, 2, 5)]
DISCOVERY, REPLICATION = 1931, 8701
BROW = ['browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight']
TARGETS = ['eyeBlinkLeft', 'eyeBlinkRight', *BROW, 'lidGapLeft', 'lidGapRight']
REGIONS = {'global': 0, 'upper': 1, 'central': 2, 'lower': 3}


def track_video(video, task_hash):
    import cv2
    import mediapipe as mp
    from tools.landmarks import detector
    from training.detail_data import digest, image_measures
    dest = CACHE / (video.parent.name + '.npz')
    source_hash = digest(video)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as data:
            if str(data['sha256']) == source_hash and str(data['task_hash']) == task_hash and int(data['version']) == 1:
                return dest
    cap = cv2.VideoCapture(str(video))
    times, points = [], []
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if rate <= 0:
            raise ValueError(f'Cannot read frames in {video}')
        with detector(ROOT / '.cache/face_landmarker.task', video=True) as model:
            while True:
                good, frame = cap.read()
                if not good:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if times and t <= times[-1]:
                    t = times[-1] + 1 / rate
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                found = model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(t * 1000))
                values = [np.nan] * 4
                if len(found.face_landmarks) == 1:
                    xy = np.array([(p.x * frame.shape[1], p.y * frame.shape[0]) for p in found.face_landmarks[0]])
                    values = image_measures(xy)
                times.append(t)
                points.append(values)
    finally:
        cap.release()
    if len(times) < 3:
        raise ValueError(f'Too few video frames in {video}')
    tmp = dest.with_suffix(f'.{os.getpid()}.part.npz')
    np.savez_compressed(tmp, pts=times, measures=np.asarray(points, dtype='f'), sha256=source_hash,
                        task_hash=task_hash, version=1)
    tmp.replace(dest)
    return dest


def tracks(rows):
    import cv2
    from training.detail_data import digest
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    task_hash = digest(ROOT / '.cache/face_landmarker.task')
    ids = [r['id'] for r in rows] + [p.stem for p in sorted(PREPARED.glob('*_bypass24.npz'))]
    for ident in ids:
        track_video(TEACHER / ident / 'performance.mp4', task_hash)
    return ids


def pool(values, pts, centers):
    """Average observations inside each latent-time bin, ignoring missing observations and padding."""
    half = np.median(np.diff(centers)) / 2
    edges = np.r_[centers[0] - half, (centers[:-1] + centers[1:]) / 2, centers[-1] + half]
    out = np.full((len(centers), values.shape[1]), np.nan, dtype='f')
    for i in range(len(centers)):
        batch = values[(pts >= edges[i]) & (pts < edges[i + 1])]
        valid = np.isfinite(batch)
        denom = valid.sum(axis=0)
        np.divide(np.where(valid, batch, 0).sum(axis=0), denom, out=out[i], where=denom > 0)
    return out


def assemble(rows):
    from runtime.rig import FACE
    from training.train import recording, vectors
    embeddings = vectors(rows, ROOT / '.cache/text-vectors')
    ids = [FACE.index(name) for name in TARGETS[:-2]]
    for row in rows:
        capture = recording(str(PREPARED / row['file']))
        with np.load(CACHE / (row['id'] + '.npz')) as video:
            video_pts, measured = video['pts'], video['measures']
        pts, latent = capture['pts'], capture['latent_t']
        used = latent <= min(pts[-1], video_pts[-1])
        centers = latent[used]
        local = np.where(capture['mask'][:, ids], capture['y'][:, ids].astype('f'), np.nan)
        target = np.column_stack([pool(local, pts, centers), pool(measured[:, :2], video_pts, centers)])
        audio = pool(capture['audio'].astype('f'), pts, centers)
        valid = np.isfinite(target).all(axis=1) & np.isfinite(audio).all(axis=1)
        if valid.sum() < 8:
            raise ValueError(f"Insufficient visible samples in {row['id']}")
        row.update(target=target[valid], audio=audio[valid], ts=centers[valid],
                   text_vector=embeddings[row['semantic']], valid_video_frames=int(np.isfinite(measured[:, 0]).sum()),
                   decoded_video_frames=len(video_pts), internal={})
        for key in KEYS:
            with np.load(TEACHER / row['id'] / (key + '.npz')) as data:
                row['internal'][key] = data['features'][used][valid].astype('f').reshape(-1, 4, 64)
    return rows


def folds(rows):
    import re
    def words(r):
        return re.sub(r'[^\u3400-\u9fffA-Za-z0-9]', '', r['transcript']).lower()
    speakers = sorted({r['speaker'] for r in rows})
    lines = sorted({r['script'] for r in rows})
    for actor in speakers:
        for line in lines:
            train = [r for r in rows if r['speaker'] != actor and r['script'] != line and r['seed'] == DISCOVERY]
            test = {s: [r for r in rows if r['speaker'] == actor and r['script'] == line and r['seed'] == s]
                    for s in (DISCOVERY, REPLICATION)}
            if not train or not all(test.values()):
                raise ValueError(f'Empty fold {actor}/{line}')
            assert {r['speaker'] for r in train}.isdisjoint({actor}) and {r['script'] for r in train}.isdisjoint({line})
            observed_train = {words(r) for r in train} - {''}
            observed_test = {words(r) for sub in test.values() for r in sub} - {''}
            if not observed_train.isdisjoint(observed_test):
                raise ValueError('Transcript appears in both train and test across different script prompts')
            yield f'{actor}/{line}', train, test


def fit(x, y):
    from scipy.linalg import solve
    mu = x.mean(axis=0)
    sd = x.std(axis=0).clip(.01, None)
    norm = (x - mu) / sd
    avg = y.mean(axis=0)
    beta = solve(norm.T @ norm + np.eye(x.shape[1]) * len(x) * .18, norm.T @ (y - avg), assume_a='pos')
    return mu, sd, beta, avg


def apply_model(x, model, muted=None):
    mu, sd, beta, avg = model
    z = (x - mu) / sd
    if muted is not None:
        z[:, muted] = 0
    return z @ beta + avg


def design(r, key=None, region='upper', shift=False):
    if key is None:
        return r['audio']
    hidden = r['internal'][key][:, REGIONS[region]]
    if shift == 'permuted':
        import zlib
        rng = np.random.default_rng(zlib.crc32(r['id'].encode()) + 8135)
        hidden = hidden[rng.permutation(len(hidden))]
    elif shift:
        # A within-clip circular shift preserves marginals and most autocorrelation.
        hidden = np.roll(hidden, max(1, len(hidden) // 2), axis=0)
    return np.column_stack([r['audio'], hidden])


def metrics(r, pred, scale):
    y = r['target']
    err = np.abs(pred - y).mean(axis=0)
    relative = err / scale
    dyn = np.abs((pred - pred.mean(axis=0)) - (y - y.mean(axis=0))).mean(axis=0) / scale
    aperture = y[:, -2:].mean(axis=1)
    wide, narrow = np.argmax(aperture), np.argmin(aperture)
    visible_pair = aperture[wide] - aperture[narrow] >= .035
    return dict(id=r['id'], blink=float(err[:2].mean()), brow=float(err[2:7].mean()),
                lid_gap=float(err[-2:].mean()), eye_score=float((relative[:2].mean() + relative[-2:].mean()) / 2),
                dynamic_eye_score=float((dyn[:2].mean() + dyn[-2:].mean()) / 2),
                aperture_pair_correct=float(pred[wide, -2:].mean() > pred[narrow, -2:].mean()) if visible_pair else None,
                channel_mae=err.tolist())


def summary(items):
    out = {}
    for k in ('blink', 'brow', 'lid_gap', 'eye_score', 'dynamic_eye_score', 'aperture_pair_correct'):
        vals = [r[k] for r in items if r[k] is not None]
        out[k] = float(np.mean(vals)) if vals else None
    out['aperture_pairs'] = sum(r['aperture_pair_correct'] is not None for r in items)
    out['takes'] = len(items)
    out['by_channel_mae'] = dict(zip(TARGETS, np.mean([r['channel_mae'] for r in items], axis=0).tolist()))
    return out


def evaluate(spec, feature, seed):
    scored = []
    for fold_id, train, test in spec:
        y = np.concatenate([r['target'] for r in train])
        scale = y.std(axis=0).clip(.005, None)
        if feature is not None:
            model = fit(np.concatenate([feature(r) for r in train]), y)
        for r in test[seed]:
            pred = (np.broadcast_to(np.median(y, axis=0), r['target'].shape) if feature is None
                    else apply_model(feature(r), model))
            scored.append(dict(fold=fold_id, **metrics(r, pred, scale)))
    return summary(scored), scored


def rank_channels(rows, key):
    """Use within-take variation to rank upper-region taps without identity/shot-level intercepts."""
    ys, xs = [], []
    for r in rows:
        y = r['target'][:, [0, 1, -2, -1]]
        x = r['internal'][key][:, REGIONS['upper']]
        ys.append(y - y.mean(axis=0))
        xs.append(x - x.mean(axis=0))
    x, y = np.concatenate(xs), np.concatenate(ys)
    cov = np.abs(x.T @ y) / np.maximum(np.linalg.norm(x, axis=0)[:, None] * np.linalg.norm(y, axis=0), 1e-8)
    return np.argsort(-cov.mean(axis=1), kind='stable')[:8]


def nested_replication(spec):
    """All selection, including the layer, excludes the final actor and final script."""
    scored = {'upper': [], 'temporal_permutation': [], 'global': [], 'audio': []}
    choices = {}
    for fold, train, test in spec:
        inner = [(line, [r for r in train if r['script'] != line],
                  {DISCOVERY: [r for r in train if r['script'] == line]}) for line in sorted({r['script'] for r in train})]
        # There is just one actor inside each outer training fold, so the inner split holds out lines.
        key = min(KEYS, key=lambda k: evaluate(inner, lambda r: design(r, k), DISCOVERY)[0]['eye_score'])
        choices[fold] = key
        for label, func in [('upper', lambda r: design(r, key)), ('global', lambda r: design(r, key, 'global')),
                            ('temporal_permutation', lambda r: design(r, key, shift='permuted')), ('audio', design)]:
            _, items = evaluate([(fold, train, test)], func, REPLICATION)
            scored[label].extend(items)
    return dict(choice_by_outer_fold=choices, scores={key: summary(val) for key, val in scored.items()},
                per_take=scored)


def readout_ablation(spec, key):
    rng = np.random.default_rng(2242)
    evidence = {'unmodified': [], 'eight_selected': [], 'eight_random': []}
    by_fold = {}
    for fold_id, train, test in spec:
        y = np.concatenate([r['target'] for r in train])
        x = np.concatenate([design(r, key) for r in train])
        model = fit(x, y)
        scale = y.std(axis=0).clip(.005, None)
        chosen = rank_channels(train, key)
        other = np.setdiff1d(np.arange(64), chosen)
        random_masks = [rng.choice(other, size=len(chosen), replace=False) for _ in range(16)]
        by_fold[fold_id] = chosen.tolist()
        for r in test[REPLICATION]:
            data = design(r, key)
            for name, index in [('unmodified', None), ('eight_selected', chosen), *[('eight_random', m) for m in random_masks]]:
                muted = None if index is None else index + r['audio'].shape[1]
                evidence[name].append(metrics(r, apply_model(data, model, muted), scale))
    stats = {k: summary(v) for k, v in evidence.items()}
    stats['eight_random']['repeats_per_take'] = 16
    stats['eight_random']['scored_take_mask_pairs'] = stats['eight_random'].pop('takes')
    stats['eight_random']['takes'] = sum(len(t[REPLICATION]) for _, _, t in spec)
    return dict(models=stats, selected_tap_offsets_per_train_fold=by_fold)


def frozen_slice(checkpoint, cached=False):
    import hashlib
    from h3.probe import raw_weights
    from safetensors import safe_open
    from training.detail_data import digest, read, save_json
    dest = CACHE / 'frozen-layer24-fc1.npz'
    receipt_path = OUT / 'frozen-slice-source.json'
    file_name = json.loads((ROOT / 'h3/workflow.json').read_text(encoding='utf-8-sig'))['6']['inputs']['unet_name']
    source = next(row for row in read(ROOT / 'source-manifest.json')['source_files']
                  if row['name'] == 'diffusion_models/' + file_name)
    if cached:
        receipt = read(receipt_path)
        if (receipt['source_checkpoint'] != file_name or receipt['checkpoint_manifest_sha256'] != source['sha256']
                or receipt['cache_sha256'] != digest(dest)):
            raise ValueError('Cached H3 slice provenance does not match its saved extraction receipt and source manifest')
    else:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Full H3 checkpoint is unavailable: {checkpoint}. Use --cached-slice to replay the verified research snapshot.')
        size = checkpoint.stat().st_size
        if checkpoint.name != file_name or size != source['bytes']:
            raise ValueError(f'Checkpoint name or byte length differs from the H3 teacher data source: {checkpoint}')
        original = raw_weights(str(checkpoint), 24)
        with safe_open(str(checkpoint), framework='np') as weights:
            widths = [weights.get_slice(f'blocks.{layer}.mlp.fc1.weight').get_shape()[1] for layer in (11, 24, 36, 49)]
        tmp = dest.with_suffix(f'.{os.getpid()}.part.npz')
        np.savez_compressed(tmp, weights=original, widths=np.asarray(widths, dtype='i'),
                            checkpoint=checkpoint.name, source_bytes=size)
        tmp.replace(dest)
        receipt = dict(source_checkpoint=file_name, source_bytes=size, checkpoint_manifest_sha256=source['sha256'],
                       checkpoint_verification='Local checkpoint name and byte length plus a fresh read of the tensor slice. Full-file SHA-256 is the recorded value in source-manifest.json.',
                       tensor='blocks.24.mlp.fc1.weight', shape=list(original.shape),
                       slice_sha256=hashlib.sha256(original.astype('<f4').tobytes()).hexdigest(),
                       cache_sha256=digest(dest), deployment_role='offline_research_only')
        save_json(receipt_path, receipt)
    with np.load(dest, allow_pickle=False) as f:
        original = f['weights']
        widths = f['widths'].tolist()
        name = str(f['checkpoint'])
        size = int(f['source_bytes'])
    if (original.shape != (128, 256) or not np.isfinite(original).all() or len(widths) != 4
            or name != file_name or size != source['bytes']
            or hashlib.sha256(original.astype('<f4').tobytes()).hexdigest() != receipt['slice_sha256']):
        raise ValueError(f'Invalid small H3 transfer cache {dest}')
    return original, dict(zip((11, 24, 36, 49), widths)), {**receipt, 'mode': 'verified_cached_replay' if cached else 'read_from_full_checkpoint'}


def weight_transfer(spec, rows, original):
    norms = np.linalg.norm(original, axis=1, keepdims=True).clip(1e-8, None)
    runs = []
    for seed in (23, 71, 101):
        rng = np.random.default_rng(seed)
        # The front adapter has no H3-native token supervision. All alternatives share this same basis.
        input_dim = rows[0]['audio'].shape[1] + len(rows[0]['text_vector'])
        projection = rng.standard_normal((input_dim, 256)).astype('f') / np.sqrt(input_dim)
        randomized = rng.standard_normal(original.shape)
        basis = {'h3_original': original / norms,
                 'h3_permuted': np.take_along_axis(original, np.argsort(rng.random(original.shape), axis=1), axis=1) / norms,
                 'norm_matched_gaussian': randomized / np.linalg.norm(randomized, axis=1, keepdims=True),
                 'adapter_only': np.eye(128, 256, dtype='f')}
        for r in rows:
            txt = np.broadcast_to(r['text_vector'] * 7, (len(r['audio']), len(r['text_vector'])))
            common = np.column_stack([r['audio'], txt]) @ projection
            r['mapped'] = {name: np.tanh(common @ matrix.T) for name, matrix in basis.items()}
        runs.append({name: evaluate(spec, lambda r, k=name: r['mapped'][k], REPLICATION)[0]
                     for name in basis})
    return dict(layer=24, tensor='blocks.24.mlp.fc1.weight', slice_shape=list(original.shape),
                inverse_quantization='Existing h3.probe.raw_weights reads the first 128 rows and reverses one intact 256-column ConvRot group.',
                seeds=[23, 71, 101], protocol='Frozen projection and width-128 front end with matched trainable ridge readouts. Candidate layer fixed before screening clips. All transfer arms use the same audio and text.',
                runs=runs, mean_eye_score={k: float(np.mean([r[k]['eye_score'] for r in runs])) for k in runs[0]})


def whole_block_pairs():
    from scipy.spatial.transform import Rotation
    from runtime.rig import FACE, quaternions
    from training.detail_data import read
    results = []
    for bypass in sorted(PREPARED.glob('*_bypass24.npz')):
        ident = bypass.stem.removesuffix('_bypass24')
        meta = [read(TEACHER / key / 'take.json') for key in (ident, bypass.stem)]
        if any(meta[0][k] != meta[1][k] for k in ('actor', 'line', 'seed', 'prompt')) or meta[1]['ablate_layer'] != 24:
            raise ValueError(f'Unmatched block-24 pair: {ident}')
        with np.load(PREPARED / (ident + '.npz')) as a, np.load(bypass) as b:
            if not np.array_equal(a['pts'], b['pts']):
                raise ValueError(f'Sample clock mismatch: {ident}')
            left, right = a['y'].astype('f'), b['y'].astype('f')
            mask = a['mask'] & b['mask']
            diff = np.abs(left - right)
            def mae(ids):
                return float(diff[:, ids][mask[:, ids]].mean())
            head = mask[:, 51:57].all(1)
            p, q = [Rotation.from_quat(quaternions(y[head, 51:57])) for y in (left, right)]
            row = dict(original=ident, bypass=bypass.stem, blink_mae=mae([FACE.index(n) for n in TARGETS[:2]]),
                       brow_mae=mae([FACE.index(n) for n in BROW]), mouth_mae=mae([i for i, n in enumerate(FACE) if n.startswith(('mouth', 'jaw'))]),
                       head_rotation_mean_degrees=float(np.rad2deg((p.inv() * q).magnitude()).mean()))
        with np.load(CACHE / (ident + '.npz')) as a, np.load(CACHE / (bypass.stem + '.npz')) as b:
            if not np.allclose(a['pts'], b['pts']):
                raise ValueError('Video clocks differ')
            dif = np.nanmean(np.abs(a['measures'] - b['measures']), axis=0)
            row.update(lid_gap_mae=dif[:2].tolist(), midface_ratio_mae=dif[2:].tolist())
        results.append(row)
    return results


def perturbation_plan(chosen, key, width):
    import torch
    rng = np.random.default_rng(935)
    random_offsets = rng.choice(np.setdiff1d(np.arange(64), chosen), size=len(chosen), replace=False).tolist()
    taps = torch.linspace(0, width - 1, 64).long().tolist()
    return dict(layer=int(key[5:7]), step=int(key[-2:]), hidden_width=width,
                tap_offsets=chosen.tolist(), original_hidden_channel_ids=[taps[i] for i in chosen],
                arms={'sham': {'offsets': chosen.tolist(), 'region': 'upper', 'strength': 0.},
                      'candidate': {'offsets': chosen.tolist(), 'region': 'upper', 'strength': 1.},
                      'random': {'offsets': random_offsets, 'region': 'upper', 'strength': 1.},
                      'lower': {'offsets': chosen.tolist(), 'region': 'lower_equal_area', 'strength': 1.}},
                actors=['A fictional middle-aged woman with wavy chestnut hair and a cream shirt',
                        'A fictional middle-aged man with a short beard in a green sweater'],
                lines=['我听着呢。', '等我一下。'], seeds=[3307, 9719],
                matched_fields=['prompt', 'sample shape', 'seed', 'sampler', 'scheduler', 'checkpoint and LoRA'],
                node='h3/nodes/detail_features/__init__.py', base_workflow='h3/workflow.json', jobs_executed=0,
                future_control='Generate all four arms under identical conditions per actor, script and seed. Compare visible native-frame lid closure and brow trajectory, jaw/lip motion, head rotation, and identity stability. Reject eye specificity if the random/equal-area control produces comparable changes or if other regions drift.')


def export_workflow(plan, arm, actor, line, seed):
    from training.detail_data import save_json
    graph = json.loads((ROOT / plan['base_workflow']).read_text(encoding='utf-8-sig'))
    label = f'a{actor}_l{line}_s{seed}_{arm}'
    setup = plan['arms'][arm]
    graph['104']['inputs'].update(prompt=(f"{plan['actors'][actor]}. Fixed camera, front-facing in soft lighting. "
               f"The person speaks a single Mandarin sentence: {plan['lines'][line]} Both eyes and the jaw stay visible. "
               'One continuous take with silence before and after speech.'), width=512, height=384, length=100)
    graph['15']['inputs']['noise_seed'] = seed
    graph['actor_detail'] = {'class_type':'ActorH3DetailIntervention', 'inputs':dict(
        model=graph['16']['inputs']['model'], layer=plan['layer'], step=plan['step'],
        tap_offsets=','.join(map(str, setup['offsets'])), region=setup['region'], strength=setup['strength'])}
    graph['16']['inputs']['model'] = ['actor_detail', 0]
    graph['92']['inputs']['filename_prefix'] = 'detail_h3/' + label
    output = OUT / 'workflows' / (label + '.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, graph)
    return output


def validate_node(plan):
    """Run the actual node wrapper on shuffled packed CPU tokens and verify exact edit support."""
    from types import SimpleNamespace
    import torch
    from h3.nodes.detail_features import ActorH3DetailIntervention
    class FakeModel:
        model = SimpleNamespace(diffusion_model=SimpleNamespace(blocks=[None] * 50))
        def clone(self):
            return FakeModel()
        def set_model_patch_replace(self, fn, family, kind, layer):
            assert (family, kind, layer) == ('dit', 'double_block', plan['layer'])
            self.fn = fn
    rng = torch.Generator().manual_seed(11)
    t, h, w, hidden = 4, 8, 8, 127
    order = torch.randperm(t*h*w, generator=rng)
    video_coords = torch.cartesian_prod(torch.arange(t), torch.arange(h), torch.arange(w))[order]
    coords = torch.cat([torch.zeros(3, 3), video_coords, torch.zeros(7, 3)]).long()
    end = len(coords) - 7
    layout = SimpleNamespace(segments=[(0, 3, 'text'), (3, end, 'video'), (end, len(coords), 'audio')], position_ids=coords)
    values = torch.randn(1, len(coords), hidden, generator=rng)
    masks = {}
    for arm, config in plan['arms'].items():
        node, = ActorH3DetailIntervention().instrument(FakeModel(), plan['layer'], plan['step'],
                       ','.join(map(str, config['offsets'])), config['region'], config['strength'])
        for i in range(plan['step'] + 2):
            res = node.fn({'img': values.clone(), 'layout':layout}, {'original_block': lambda v: {'img':v['img'], 'status':3}})
            delta = (res['img'] != values)[0]
            if res['status'] != 3:
                raise AssertionError('Other output keys changed')
            if i != plan['step'] or arm == 'sham':
                if delta.any():
                    raise AssertionError('Touched an unintended step or sham run')
                continue
            y0, y1 = (1, 4) if config['region'] == 'upper' else (4, 7)
            region = (video_coords[:, 1] >= y0) & (video_coords[:, 1] < y1) & (video_coords[:, 2] >= 2) & (video_coords[:, 2] < 6)
            positions = torch.where(region)[0] + 3
            taps = torch.linspace(0, hidden - 1, 64).long()[config['offsets']]
            expected = torch.zeros_like(delta)
            expected[positions[:,None], taps[None,:]] = True
            if not torch.equal(delta, expected):
                raise AssertionError(f'Unexpected token/channel modification in {arm}')
            for y in range(y0, y1):
                ids = torch.where((video_coords[:, 1] == y) & (video_coords[:, 2] == 2))[0] + 3
                new = res['img'][0][ids[:, None], taps[None, :]]
                old = values[0][ids[:, None], taps[None, :]]
                if not torch.allclose(new, old.mean(0).expand_as(new), atol=1e-6):
                    raise AssertionError('Temporal means were not preserved')
            masks[arm] = int(delta.sum())
    return dict(device='CPU', validated='Time gate, packed layout with permuted token order, temporal replacement, equal-area control, selected channels, no-op and preservation of all audio/text tokens.',
                numeric_changes_per_active_arm=masks, teacher_renders=0)


def run(rows, checkpoint, cached):
    from training.detail_data import save_json
    from threadpoolctl import threadpool_limits
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        records = assemble(rows)
        spec = list(folds(records))
        totals = {s: {kind: evaluate(spec, fn, s)[0] for kind, fn in [('train_median', None), ('audio', design)]}
                  for s in (DISCOVERY, REPLICATION)}
        discovery = {key: evaluate(spec, lambda r, k=key: design(r, k), DISCOVERY)[0] for key in KEYS}
        ranked = sorted(KEYS, key=lambda k: discovery[k]['eye_score'])
        primary = ranked[0]
        reports = {}
        detail = {}
        for key in dict.fromkeys([primary, 'layer24_step02']):
            detail[key] = {}
            variants = {'upper': ('upper', False), 'shifted_upper': ('upper', True),
                        'temporal_permutation': ('upper', 'permuted'), 'lower': ('lower', False), 'global': ('global', False)}
            reports[key] = {}
            for label, (region, shifted) in variants.items():
                stats, per_take = evaluate(spec, lambda r: design(r, key, region, shifted), REPLICATION)
                reports[key][label] = stats
                detail[key][label] = per_take
        original, widths, weight_source = frozen_slice(checkpoint, cached)
        raw = weight_transfer(spec, records, original)
        from training.detail_data import digest, relative
        raw['checkpoint_name'] = weight_source['source_checkpoint']
        raw['provenance'] = weight_source
        raw['frozen_cache'] = relative(CACHE / 'frozen-layer24-fc1.npz')
        raw['cache_sha256'] = digest(CACHE / 'frozen-layer24-fc1.npz')
        masked = readout_ablation(spec, primary)
        nested = nested_replication(spec)
        matched = [(key, [r for r in train if r['context_matched']],
                    {s: [r for r in rs if r['context_matched']] for s, rs in test.items()}) for key, train, test in spec]
        matched_scores = {kind: evaluate(matched, func, REPLICATION)[0] for kind, func in (
            ('audio', design), ('upper', lambda r: design(r, primary)),
            ('temporal_permutation', lambda r: design(r, primary, shift='permuted')))}
    full_rank = rank_channels([r for r in records if r['seed'] == DISCOVERY], primary)
    width = widths[int(primary[5:7])]
    plan = perturbation_plan(full_rank, primary, width)
    node_result = validate_node(plan)
    if cached:
        from training.detail_data import read
        official = read(OUT / 'probe.json')
        if (official['raw_weight_transfer']['provenance']['slice_sha256'] != weight_source['slice_sha256']
                or official['primary'] != primary):
            raise ValueError('Offline replay disagrees with the formal probe source or selected candidate')
        expected = official['raw_weight_transfer']['mean_eye_score']
        delta = max(abs(v - expected[k]) for k, v in raw['mean_eye_score'].items())
        receipt = dict(mode=weight_source['mode'], tensor=weight_source['tensor'], slice_sha256=weight_source['slice_sha256'],
                       reference='evidence/detail-h3/probe.json', max_abs_transfer_score_difference=delta,
                       agrees_with_full_checkpoint=delta <= 1e-8, deployment_role=weight_source['deployment_role'])
        save_json(OUT / 'cached-replay.json', receipt)
        if not receipt['agrees_with_full_checkpoint']:
            raise ValueError(f'Frozen snapshot replay differs from checkpoint results by {delta}')
        print(json.dumps(receipt), flush=True)
        return
    save_json(OUT / 'local-intervention-plan.json', plan)
    for arm in plan['arms']:
        export_workflow(plan, arm, 0, 0, plan['seeds'][0])
    report = dict(protocol={'discovery_seed': DISCOVERY, 'unseen_replication_seed': REPLICATION,
                    'folds':'Hold out both actor-prompt and script. Train on the discovery seed and test the held-out intersection of that actor and line.',
                    'group_counts':[len({r['speaker'] for r in records}),len({r['script'] for r in records})],
                    'training_and_test_ids': {k: {'train':[r['id'] for r in tr], 'test':{str(s):[r['id'] for r in rs] for s, rs in te.items()}} for k, tr, te in spec},
                    'target':'MediaPipe facial coefficients and 2D landmark aperture divided by eye width from separately decoded frames. Both depend on the same tracker.',
                    'sample_unit':'One mean per measured video-latent bin before the end of the video. Aggregate first by take, then equally across takes.',
                    'metric':'eye_score is the equal average of blink and aperture MAE, each scaled by its training-fold channel standard deviations (floor 0.005). Lower is better. Brow MAE is separate.',
                    'positive_pair':'Within a take compare largest and smallest measured mean lid aperture, minimum 0.035 eye-width spread. Not a controlled eye-only intervention.',
                    'taps':'64 equally spaced hidden coordinates in each of four pooled spatial windows. The upper window spans the central half-width of the upper frame, independent of face tracking.',
                    'readout_intervention':'Mean replacement in the fitted external readout. In-model selected-channel intervention remains unrendered.',
                    'limits':'Two generated identity prompts, four lines, two seeds. Fixed temporal pooling misses rapid motion. Shape ratio changes can reflect pose and do not verify identity.'},
                  coverage={'takes':len(records), 'scored_latent_bins':sum(len(r['target']) for r in records),
                            'video_frames_observed':sum(r['valid_video_frames'] for r in records),
                            'video_frames_decoded':sum(r['decoded_video_frames'] for r in records)},
                  baseline=totals, discovery_order=ranked, discovery_upper=discovery,
                  replication=reports, primary=primary, prenominated='layer24_step02', readout_mask=masked,
                  selection_scope='The discovery ranking sees both actor identities and all scripts on its own seed. For entirely novel actor/script selection, use the nested result.',
                  nested_replication={k: v for k, v in nested.items() if k != 'per_take'},
                  waveform_transcript_check={'actual_exact_words_overlap_train_test': False,
                                             'passed_original_cer_gate': sum(r['context_matched'] for r in records),
                                             'matched_subset_replication': matched_scores},
                  exploratory_offsets_on_all_discovery=full_rank.tolist(), raw_weight_transfer=raw,
                  cached_full_block24_pairs=whole_block_pairs(), local_node_validation=node_result)
    save_json(OUT / 'probe.json', report)
    detail['nested'] = nested['per_take']
    save_json(OUT / 'replication-takes.json', detail)
    print(json.dumps(dict(winner=primary, replication=reports[primary]['upper']['eye_score'],
                          shuffle=reports[primary]['shifted_upper']['eye_score'], audio=totals[REPLICATION]['audio']['eye_score'],
                          raw=raw['mean_eye_score'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track-only', action='store_true')
    parser.add_argument('--emit-workflow', choices=['sham','candidate','random','lower'])
    parser.add_argument('--actor', type=int, choices=(0, 1), default=0)
    parser.add_argument('--line', type=int, choices=(0, 1), default=0)
    parser.add_argument('--seed', type=int, default=3307)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument('--checkpoint', type=Path, help='Read the H3 teacher checkpoint used by the captures')
    weights.add_argument('--cached-slice', action='store_true', help='Replay the verified offline slice into a separate receipt')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from training.detail_data import read
    if args.emit_workflow:
        print(export_workflow(read(OUT / 'local-intervention-plan.json'), args.emit_workflow, args.actor, args.line, args.seed))
        return
    checkpoint = args.checkpoint or Path(os.getenv('ACTOR_H3_CHECKPOINT',
                     'F:/ComfyUI/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors'))
    if not args.track_only and not args.cached_slice and not checkpoint.is_file():
        parser.error(f'Full teacher checkpoint is missing at {checkpoint}. Use --cached-slice to replay a saved extraction.')
    rows = read(PREPARED / 'manifest.json')['recordings']
    ids = tracks(rows)
    print(f'Measured {len(ids)} H3 videos', flush=True)
    if not args.track_only:
        run(rows, checkpoint, args.cached_slice)


if __name__ == '__main__':
    main()
