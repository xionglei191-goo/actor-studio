"""Fit the acoustic smile correction to verified EmotionTalk training trajectories."""
import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
import zipfile
import numpy as np
from scipy.signal import lfilter
from runtime.features import FPS
from runtime.rig import FACE
from runtime.smile_prosody import acoustic_features, FILTERS

def fit(prepared, shards, manifest):
    with manifest.open(encoding='utf-8-sig') as stream:
        labels = {r['id']: r for r in csv.DictReader(stream)}
    selected = {r['id'] for r in prepared['records'] if not r.get('reason') and r['role'] == 'train_full'
                and r['label'] == 'joy' and labels[r['id']]['labels_agree'] == '1' and r['voiced'] >= 32}
    by_speaker = defaultdict(list)
    smile = [FACE.index('mouthSmile' + side) for side in ('Left', 'Right')]
    blink = [FACE.index('eyeBlink' + side) for side in ('Left', 'Right')]
    for shard in prepared['shards']:
        ids = selected.intersection(shard['ids'])
        if not ids:
            continue
        with zipfile.ZipFile(shards / shard['name']) as archive:
            for uid in sorted(ids):
                with np.load(io.BytesIO(archive.read(uid + '.npz')), allow_pickle=False) as trajectory:
                    face = trajectory['face']
                    use = trajectory['speech'] & (face[:, blink].max(axis=1) < .5)
                    if use.sum() < 24:
                        continue
                    x = acoustic_features(trajectory['audio'])
                    x = np.column_stack([lfilter([a], [1., a - 1.], x, axis=0) for a in FILTERS])[use]
                    y = face[:, smile].mean(axis=1)[use].astype(float)
                mean_x, mean_y = x.mean(0), y.mean()
                dx, dy = x - mean_x, y - mean_y
                by_speaker[labels[uid]['speaker']].append((dx.T @ dx / len(dx), dx.T @ dy / len(dx), mean_x, mean_y))
    covariances, responses, centers = [], [], []
    for utterances in by_speaker.values():
        c, b, mx, my = map(np.asarray, zip(*utterances))
        dx, dy = mx - mx.mean(0), my - my.mean()
        covariances.append(c.mean(0) + .5 * dx.T @ dx / len(dx))
        responses.append(b.mean(0) + .5 * dx.T @ dy / len(dx))
        centers.append(mx.mean(0))
    if not centers:
        raise ValueError('No qualifying training trajectories')
    cov = np.mean(covariances, axis=0)
    weights = np.linalg.solve(cov + .1 * np.diag(np.maximum(np.diag(cov), .005)), np.mean(responses, axis=0))
    return dict(source='BAAI/Emotiontalk', revision='adbc17fc944e8cf2873643906160c6ca0259ab61',
                license='CC-BY-NC-SA-4.0', fps=FPS, speakers=len(by_speaker), recordings=sum(map(len,by_speaker.values())),
                weights=weights.reshape(2,-1).round(7).tolist(), center=round(float(np.mean(centers,axis=0) @ weights),7))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prepared', type=Path)
    parser.add_argument('shards', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    recipe = json.loads(args.prepared.read_text(encoding='utf8'))
    result = fit(recipe, args.shards, args.manifest)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')

