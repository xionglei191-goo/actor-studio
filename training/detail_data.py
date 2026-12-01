"""Build a local, source-aware detail manifest and measure visible 2-D facial motion."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.rig import FACE, JOINTS, OUTPUT_DIM

DATA = ROOT / "evidence/detail-data"
TRACKS = [*FACE, *[f"{joint}.rotation6.{axis}" for joint in ['head', *JOINTS] for axis in range(6)]]
MEASURES = ['lidGapLeft', 'lidGapRight', 'midfaceWidthRatio', 'noseBridgeRatio']


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def studio_route(file):
    """The public mounts and named GLBs served by runtime/serve.py."""
    if file.startswith(('reference/', 'assets/detail/', 'assets/detail-graph/', 'web/')):
        return '/' + file
    if file == 'evidence/detail-demo.mp4':
        return '/samples/detail-demo.mp4'
    if file in {'assets/' + name for name in ('portrait-bust.glb', 'reference-actor.glb', 'detailed-actor.glb', 'studio-plate.jpg')}:
        return '/' + file
    return None


def playback_geometry():
    meta_path = ROOT / 'assets/detail/metadata.json'
    graph_path = ROOT / 'assets/detail-graph/model.json'
    if not meta_path.is_file() or not graph_path.is_file():
        return None
    metadata, graph = read(meta_path), read(graph_path)
    asset = ROOT / metadata['asset'].lstrip('/')
    graph_asset = ROOT / 'assets' / graph['asset']
    data = graph_path.parent / graph['weights']
    if graph_asset.resolve() != asset.resolve():
        raise ValueError('Graph and asset metadata reference different GLB files')
    resources = {}
    source = ROOT / 'web/eye-optics.js'
    bundle = ROOT / 'web/studio.bundle.js'
    files = [('geometry', asset), ('geometry_metadata', meta_path), ('graph_descriptor', graph_path),
             ('graph_weights', data), ('graph_decoder', graph_path.parent / 'decoder.mjs'),
             ('eye_shader_source', source), ('browser_bundle', bundle)]
    for name, path in files:
        file = relative(path)
        route = studio_route(file)
        if route is None:
            raise ValueError(f'Playback asset lacks a studio route: {file}')
        resources[name] = dict(file=file, studio_path=route, bytes=path.stat().st_size, sha256=digest(path))
    glsl = re.search(r'const\s+optics\s*=\s*/\*\s*glsl\s*\*/\s*`([\s\S]+?)`', source.read_text(encoding='utf8'))
    bundle_text = bundle.read_text(encoding='utf8')
    optics_path = ROOT / 'evidence/detail-eye-optics.json'
    optics = read(optics_path) if optics_path.is_file() else {}
    graph_check_path = ROOT / 'evidence/detail-graph-runtime.json'
    graph_check = read(graph_check_path) if graph_check_path.is_file() else {}
    verified_graph = graph_check.get('assetSha256') == resources['geometry']['sha256']
    return dict(role='browser_geometry_graph_and_eye_rendering', resources=resources,
                geometry_matches_graph=resources['geometry']['sha256'] == graph['assetSha256'],
                weight_bytes_match_descriptor=data.stat().st_size == graph['byteLength'],
                weights_match_descriptor=resources['graph_weights']['sha256'] == graph['weightsSha256'],
                shader_glsl_found_in_played_bundle=bool(glsl and glsl.group(1) in bundle_text),
                optics_receipt_matches_asset_and_shader=(optics.get('assetSHA256') == resources['geometry']['sha256']
                    and optics.get('geometrySHA256') == resources['geometry_metadata']['sha256']
                    and optics.get('shaderSHA256AtEvaluation') == resources['eye_shader_source']['sha256']),
                graph_runtime_receipt_matches_asset=verified_graph,
                bound_lid_overlays=graph_check.get('overlays') if verified_graph else None)


def save_json(path, value):
    tmp = path.with_suffix(f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def playback_sample(playback, register, out):
    video = ROOT / 'evidence/detail-demo.mp4'
    receipt = out / 'playback-sample.json'
    if not video.exists() or not playback:
        return None
    key = digest(video)
    sources = {name: entry['sha256'] for name, entry in playback['resources'].items()}
    if register:
        ffmpeg = Path(os.getenv('ACTOR_FFMPEG', 'F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe'))
        probe = os.getenv('ACTOR_FFPROBE') or shutil.which('ffprobe') or str(ffmpeg.with_name('ffprobe' + ffmpeg.suffix))
        media = json.loads(subprocess.check_output([probe, '-v', 'error', '-show_entries',
                           'format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate,sample_rate',
                           '-of', 'json', str(video)], encoding='utf8'))
        for file in ('detail-player', 'detail-live'):
            check = read(ROOT / ('evidence/' + file + '.json'))
            if not check['passed'] or check['playback']['detailGraph']['assetSha256'] != sources['geometry']:
                raise ValueError(f'{file} did not pass on the asset attributed to this export')
        save_json(receipt, dict(source='browser_audio_render', file=relative(video), sha256=key, bytes=video.stat().st_size,
                  export_command='node tools/export-video.mjs --detail', runtime_sha256=sources, media=media,
                  input_sha256={file: digest(ROOT / file) for file in ['web/sample.json','evidence/voice-stream.wav']},
                  provenance='Registered after final export with matching browser check receipts. Media fields read by ffprobe.'))
    if not receipt.exists():
        return None
    recorded = read(receipt)
    if key != recorded['sha256']:
        return dict(id='render/detail-demo', source='browser_audio_render', identity='reference-model', group='reference-model',
                    file=relative(video), sha256=key, bytes=video.stat().st_size, registered_export=False,
                    labels={'observations':'rendered_pixels', 'asset_version':'unobserved'})
    return dict(id='render/detail-demo', source='browser_audio_render', identity='reference-model', group='reference-model',
                file=relative(video), sha256=key, bytes=recorded['bytes'], export_manifest=relative(receipt),
                registered_export=True, matches_current_runtime=recorded['runtime_sha256'] == sources,
                labels={'observations':'rendered_pixels', 'time_aligned_reference_audio':'asset_exact'})


def image_measures(xy):
    """Aperture normal to the eye-corner axis, divided by eye width, in image pixels."""
    def lid(corners, upper, lower):
        axis = xy[corners[1]] - xy[corners[0]]
        norm = np.linalg.norm(axis)
        normal = np.array([-axis[1], axis[0]]) / max(norm, 1e-6)
        return float(np.mean(np.abs((xy[upper] - xy[lower]) @ normal)) / max(norm, 1e-6))

    span = max(np.linalg.norm(xy[33] - xy[263]), 1e-6)
    return [lid((362, 263), [385, 386, 387], [380, 374, 373]),
            lid((33, 133), [160, 159, 158], [144, 145, 153]),
            float(np.linalg.norm(xy[98] - xy[327]) / span),
            float(np.linalg.norm(xy[168] - xy[1]) / span)]


def portrait(path, provenance, generation, model, out):
    import mediapipe as mp
    from PIL import Image
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB')).copy()
    output = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    width, height = rgb.shape[1], rgb.shape[0]
    if len(output.face_landmarks) != 1:
        raise ValueError(f'Expected one face in {path}')
    xy = np.array([(p.x * width, p.y * height) for p in output.face_landmarks[0]])
    if xy.shape != (478, 2) or not np.isfinite(xy).all():
        raise ValueError(f'Invalid image fit in {path}')
    closed_pair = bool(generation and generation.get('paired_lid_closure'))
    valid = [True] * len(xy)
    if closed_pair:
        valid[468:] = [False] * 10
    xy_output = [p if keep else None for p, keep in zip(xy.round(3).tolist(), valid)]
    label_path = out / (path.stem + '-landmarks.json')
    save_json(label_path, dict(units='image pixels with origin at top left', image=relative(path),
                               estimator='MediaPipe Face Landmarker', xy=xy_output, usable_fit=valid,
                               iris_visible={'left':not closed_pair, 'right':not closed_pair},
                               mask_semantics='True permits a model-estimated 2D fitting constraint. Hidden iris points have a false mask and no coordinate.',
                               measures=dict(zip(MEASURES, image_measures(xy)))))
    record = dict(id='portrait/' + path.stem, identity='reference-model', source=provenance,
                  file=relative(path), sha256=digest(path), dimensions=[width, height],
                  group='reference-model', controls=[], labels={'pixel_rgb': provenance,
                  'visible_face_xy': 'model_fit', 'image_ratios': 'model_fit'},
                  fit_file=relative(label_path), view_coverage='visible surface under this image pose',
                  unobserved=['metric_depth', 'occluded_surface', 'pore_displacement_mm',
                              'muscle_force', 'pupil_dynamics', 'tear_flow', 'motion'])
    if generation:
        record.update(generation=generation, identity_basis='conditioned appearance prior')
    record['usable_fit_points'] = sum(valid)
    if closed_pair:
        record['unobserved'].extend(['iris_position', 'pupil_boundary'])
    return record


def geometry(path):
    import struct
    with path.open('rb') as f:
        magic, version, length, size, kind = struct.unpack('<4sIIII', f.read(20))
        if (magic, version, length, kind) != (b'glTF', 2, path.stat().st_size, 0x4e4f534a):
            raise ValueError(f'Invalid GLB header: {path}')
        doc = json.loads(f.read(size))
    meshes = doc['meshes']
    return dict(id='geometry/' + path.stem, source='authored_geometry', identity='reference-model',
                group='reference-model', file=relative(path), sha256=digest(path),
                mesh_count=len(meshes), skin_count=len(doc.get('skins', [])),
                morph_names=sorted({n for m in meshes for n in m.get('extras', {}).get('targetNames', [])}),
                labels={'authored_vertices_and_targets': 'asset_exact'},
                unobserved=['reference_subject_metric_geometry', 'real_muscle_activation'])


def detailed_geometry():
    """Index authored controls and existing controlled renders separately from image-estimated labels."""
    from PIL import Image
    source = ROOT / 'assets/detail/graph-source.npz'
    if not source.exists():
        return
    meta_path = ROOT / 'assets/detail/metadata.json'
    meta = read(meta_path)
    if studio_route(relative(source)) != meta['graphSource']:
        raise ValueError('Geometry source disagrees with the published asset route')
    with np.load(source, allow_pickle=False) as data:
        xyz, triangles, morphs = data['vertices'], data['triangles'], data['morphs']
        lm, names = data['landmark_indices'], data['morph_names'].tolist()
        if (xyz.shape[1] != 3 or triangles.shape[1] != 3 or morphs.shape != (len(names), *xyz.shape)
                or min(triangles.min(), lm.min()) < 0 or max(triangles.max(), lm.max()) >= len(xyz)
                or not np.isfinite(xyz).all() or not np.isfinite(morphs).all()):
            raise ValueError('Inconsistent detailed geometry labels')
        yield dict(id='geometry/detail-skin-targets', identity='reference-model', group='reference-model',
                   source='known_mesh_targets', file=relative(source), sha256=digest(source),
                   parent=meta['asset'].lstrip('/'), metadata=relative(meta_path), vertex_count=len(xyz),
                   triangle_count=len(triangles), measured_indices=len(lm), controls=names,
                   unit=meta['units'], axes=meta['coordinateSystem'], labels={'neutral_xyz_morph_deltas':'asset_exact'},
                   unobserved=['individual_tissue_motion', 'reference_subject_depth'])
    renders = [('front', '01 Face', 0, 0., 0.), ('three-quarter', '02 Three quarter', 35, 0., 0.),
               ('eye', '03 Right eye', -10, 0., 0.), ('blink', '03 Right eye', -10, 1., 0.),
               ('mouth', '04 Lips', 12, 0., .78)]
    scene = ROOT / 'assets/detailed-actor.blend'
    for name, camera, yaw, blink, jaw in renders:
        image = ROOT / f'evidence/detail-asset-{name}.png'
        if not image.exists():
            continue
        with Image.open(image) as data:
            size = list(data.size)
            data.verify()
        yield dict(id='render/' + name, source='controlled_render', identity='reference-model', group='reference-model',
                   file=relative(image), sha256=digest(image), dimensions=size,
                   authoring_source='tools/build_detailed_actor.py', scene=relative(scene), camera=camera,
                   azimuth_deg=yaw, controls={'eyeBlinkLeft':blink, 'eyeBlinkRight':blink, 'jawOpen':jaw},
                   labels={'rgb':'rendered_pixels', 'camera_and_controls':'asset_exact'},
                   unobserved=['per_pixel_metric_depth', 'real_capture', 'muscle_force'])
    report_path = ROOT / 'evidence/detail-graph.json'
    if report_path.is_file():
        evaluation = read(report_path)
        if evaluation['sourceSha256'] != digest(source):
            return  # A new mesh may have arrived before its new training report.
        yield dict(id='geometry/synthetic-graph-training', source='synthetic_training_recipe',
                   group='reference-model', identity='reference-model', file=relative(report_path),
                   sha256=digest(report_path), shape_source=relative(source), generator='training/detail_graph.py',
                   seed=evaluation['seed'], split=evaluation['split'], group_counts=evaluation['groups'],
                   frame_counts=evaluation['frames'], labels={'target_displacements':'synthetic_geometry_rule'},
                   unobserved=['measured_tissue_displacements', 'reference_subject_muscle_excitation'])


def capture_mask(path, expected):
    with np.load(path, allow_pickle=False) as data:
        targets = data['y']
        mask = data['mask']
        audio = data['audio']
        if targets.shape != (expected, OUTPUT_DIM) or audio.shape != (expected, 67):
            raise ValueError(f'Unexpected motion or audio dimensions in {path}')
        validity = np.broadcast_to(mask, targets.shape)
        if mask.dtype != np.bool_ or not np.isfinite(audio).all() or not np.isfinite(targets[validity]).all():
            raise ValueError(f'Invalid observed values in {path}')
        return validity.any(axis=0), int(np.count_nonzero(validity))


def profiles(mask, table):
    channels = np.flatnonzero(mask).tolist()
    key = hashlib.sha256(bytes(mask)).hexdigest()[:12]
    table.setdefault(key, [TRACKS[i] for i in channels])
    return key


def real_captures(table):
    cache = ROOT / '.cache'
    pool = cache / 'captures'
    records = {r['id']: r for r in read(pool / 'manifest.json')['recordings']}
    archive = cache / '3D-CAVFA.zip'
    with zipfile.ZipFile(archive) as z:
        members = set(z.namelist())
    for rec in read(cache / 'prepared/manifest.json')['recordings']:
        path = cache / 'prepared' / rec['file']
        source = rec['source']
        if source == 'BEAT':
            orig = records[path.stem.removeprefix('beat_')]
            files = {k: relative(pool / orig[k]) for k in ('wav', 'pose', 'face', 'alignment') if k in orig}
            if not all((ROOT / p).is_file() for p in files.values()):
                raise FileNotFoundError(files)
        elif source == 'CAVFA':
            name = path.stem.removeprefix('cavfa_')
            prefix = '3D-CAVFA/' + rec['speaker'] + '/' + rec['script'].rsplit('_', 1)[0]
            entries = [prefix + '/audio_wav/' + name + '.wav', prefix + '/bs_npy/' + name + '.npy']
            if not set(entries) <= members:
                raise FileNotFoundError(entries)
            files = {'archive': relative(archive), 'members': entries}
        else:
            raise ValueError(source)
        channels, count = capture_mask(path, rec['frames'])
        yield dict(id='capture/' + path.stem, source='human_capture', dataset=source, file=relative(path),
                   identity=source + '/' + rec['speaker'], script=source + '/' + rec['script'],
                   language=rec['language'], split=rec['split'], raw=files, frames=rec['frames'],
                   fps=30, control_profile=profiles(channels, table), observed_target_values=count,
                   labels={'audio_and_fitted_controls': 'capture_product'}, mask_key='mask')


def h3_captures(table):
    cache = ROOT / '.cache'
    for rec in read(cache / 'h3-prepared/manifest.json')['recordings']:
        ident = rec['id']
        take = cache / 'teacher' / ident
        video = take / 'performance.mp4'
        capture = read(take / 'take.json')
        path = cache / 'h3-prepared' / rec['file']
        channels, count = capture_mask(path, rec['frames'])
        with np.load(path) as data:
            latent_time = data['latent_t']
        keys = [f'layer{layer:02d}_step{step:02d}.npz' for layer in (11, 24, 36, 49) for step in (0, 2, 5)]
        for key in keys:
            with np.load(take / key) as data:
                a = data['features']
                if a.shape != (len(latent_time), 256) or not np.isfinite(a).all():
                    raise ValueError(f'Invalid cached activation in {take / key}')
        yield dict(id='h3/' + ident, source='generated_performance', identity='H3-prompt/' + rec['speaker'],
                   script='H3-prompt/' + rec['script'], seed=rec['seed'],condition=rec['condition'],
                   intended=capture['text'], history_prompt=capture['history'], transcript=rec['transcript'],
                   transcript_pass=rec['context_matched'], audio_cer=rec['cer'], file=relative(path),
                   video=relative(video), sha256_video=digest(video), metadata=relative(take / 'take.json'),
                   frames=rec['frames'], fps=30, source_fps=rec['fps'], control_profile=profiles(channels, table),
                   observed_target_values=count, mask_key='mask', activations=[relative(take / k) for k in keys],
                   labels={'video_audio': 'generated_pixels_audio', 'face_head_2d_pose': 'model_fit',
                           'pooled_internal_features': 'instrument_exact', 'actual_emotion': 'unobserved'})


def capture_split_audit(rows):
    out = {}
    for data in {r['dataset'] for r in rows if r['source'] == 'human_capture'}:
        captured = [r for r in rows if r.get('dataset') == data]
        out[data] = {}
        for key in ('script', 'identity'):
            sets = {s: {r[key] for r in captured if r['split'] == s} for s in ('train', 'val', 'test')}
            overlap = (sets['train'] & sets['val']) | (sets['train'] & sets['test']) | (sets['val'] & sets['test'])
            if overlap:
                raise ValueError(f'{data} {key} occurs across splits: {sorted(overlap)[:5]}')
            out[data][key] = {'group_counts': {name: len(groups) for name, groups in sets.items()}, 'overlap': len(overlap)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA)
    parser.add_argument('--register-demo', action='store_true', help='Register the just-exported browser sample and its checked renderer inputs')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    from tools.landmarks import detector
    origins = ROOT / 'reference/detail/generation.json'
    generation = read(origins)
    table = {}
    with detector(ROOT / '.cache/face_landmarker.task') as model:
        rows = [portrait(ROOT / 'reference/model.png', 'reference_pixels', None, model, out)]
        for entry in generation['outputs']:
            image = origins.parent / entry['file']
            if entry['geometric_ground_truth'] is not False:
                raise ValueError(f'Unknown geometric provenance of {image}')
            evidence = dict(file=relative(origins), generator=generation['generator'], purpose=entry['purpose'],
                            reference=relative((origins.parent / entry.get('reference', generation['reference'])).resolve()),
                            paired_lid_closure=entry['file'] == 'front-closed.png', prompt=entry['prompt'])
            rows.append(portrait(image, 'generated_pixels', evidence, model, out))
    closure = next((r for r in rows if r.get('generation', {}).get('paired_lid_closure')), None)
    if closure:
        original = next(r for r in rows if r['file'] == closure['generation']['reference'])
        states = [read(ROOT / r['fit_file']) for r in (original, closure)]
        measured = {k: [state['measures'][k] for state in states] for k in MEASURES}
        save_json(out / 'closure-pair.json', dict(group='reference-model', source='generated_image_pair',
                  open=original['id'], closed=closure['id'], open_then_closed=measured,
                  bilateral_closure_detected=all(measured[k][1] < measured[k][0] for k in MEASURES[:2]),
                  closed_iris_observations=sum(states[1]['usable_fit'][468:]),
                  limit='Two generated images provide static fit constraints. No blink time, velocity, or physical muscle force is observed.'))
    rows.extend(geometry(p) for p in sorted((ROOT / 'assets').glob('*.glb')))
    rows.extend(detailed_geometry())
    playback = playback_geometry()
    if playback:
        for role, resource in playback['resources'].items():
            if role == 'geometry':
                continue  # Each GLB already has its own geometry record.
            rows.append(dict(id='runtime/' + role, source='playback_component', group='reference-model',
                             identity='reference-model', role=role, training_supervision=False, **resource))
        demo = playback_sample(playback, args.register_demo, out)
        if demo:
            rows.append(demo)
    rows.extend(real_captures(table))
    rows.extend(h3_captures(table))
    for record in rows:
        uri = studio_route(record['file'])
        if uri is not None:
            record['studio_path'] = uri
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate records')
    index = out / 'manifest.jsonl'
    tmp = index.with_suffix(f'.{os.getpid()}.part')
    with tmp.open('w', encoding='utf8') as f:
        for record in rows:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    tmp.replace(index)
    eye_coverage = {}
    for record in rows:
        if 'control_profile' in record:
            name = record.get('dataset', record['source'])
            group = eye_coverage.setdefault(name, dict(recordings=0, with_bilateral_blink=0))
            group['recordings'] += 1
            channels = table[record['control_profile']]
            group['with_bilateral_blink'] += int({'eyeBlinkLeft', 'eyeBlinkRight'} <= set(channels))
    report = dict(schema=1, primary_key='id', relative_to='actor-studio', index=relative(index),
                  sha256=digest(index), counts=dict(Counter(r['source'] for r in rows)),
                  datasets=read(ROOT / 'source-manifest.json')['datasets'], control_profiles=table,
                  visible_blink_coverage_by_source=eye_coverage,
                  human_capture_split_by_dataset_id=capture_split_audit(rows),
                  playback_geometry=playback,
                  confidence_definitions={
                      'reference_pixels':'User-supplied image values, with no verified camera or real depth.',
                      'generated_pixels':'Generated appearance prior. Pores, pose and identity agreement are uncalibrated.',
                      'asset_exact':'Exact in this authored asset coordinate system only.',
                      'rendered_pixels':'Observed RGB from the named scene, camera and posed authored rig.',
                      'synthetic_geometry_rule':'Reproducible output of the documented geometry rule and seed. It does not measure tissue mechanics.',
                      'capture_product':'Human performance with vendor-fitted motion controls. Use only valid mask entries.',
                      'generated_pixels_audio':'Recorded from this synthetic H3 run. Intended identity is a prompt group.',
                      'model_fit':'Image-model estimate. Detection and frame coverage do not calibrate accuracy.',
                      'instrument_exact':'Pooled, subsampled intermediate values at specified H3 block and denoising step.',
                      'unobserved':'Exclude from loss. No zero target or confidence probability is imputed.'},
                  unknowns=['pupil diameter in millimeters', 'tear dynamics', 'muscle force',
                            'reference identity hidden surface', 'inner state or intention as ground truth'],
                  split_rule='Group all crops, frames, conditions and seeds of a held-out actor or script away from training. Reference derivatives share one identity group.',
                  h3_timing='Frame targets at 30 Hz are resampled from nominal 24 fps video. Sparse H3 latent frames have their own timestamps.')
    save_json(out / 'summary.json', report)
    print(json.dumps(report['counts']))


if __name__ == '__main__':
    main()
