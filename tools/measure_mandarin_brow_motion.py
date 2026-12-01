"""Estimate brow motion in Mandarin BEAT2 after validating the decoder on paired English captures."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.measure_mandarin_jaw import SCRIPT_ENDS
from training.datasets_dialogue import parse_textgrid_words

CHANNELS = ('browInnerUp','browOuterUpLeft','browOuterUpRight','browDownLeft','browDownRight',
            'eyeWideLeft','eyeWideRight')


def expression_track(path):
    with np.load(path,allow_pickle=False) as track:
        rate = float(track['mocap_frame_rate'].item())
        values = np.column_stack((track['expressions'],track['poses'][:,66:69]))
    return values,rate


def pairs(folder):
    recordings = []
    for path in sorted(folder.glob('*/pose.npz')):
        face_path = path.with_name('face.json')
        if not face_path.is_file():
            continue
        face = json.loads(face_path.read_text(encoding='utf-8-sig'))
        x,rate = expression_track(path)
        times = np.array([r['time'] for r in face['frames']])
        if len(x)<12 or abs(len(x)/rate-times[-1])>.30 or np.ptp(x[:,:100],axis=0).max()<1.e-5:
            continue
        idx = np.linspace(5,len(x)-6,170).astype(int)
        raw = np.array([r['weights'] for r in face['frames']])[:,[face['names'].index(k) for k in CHANNELS]]
        y = np.column_stack([np.interp(idx/rate,times,channel) for channel in raw.T])
        recordings.append((int(path.parent.name.split('_')[0]),x[idx],y))
    return recordings


def decoder(records):
    x = np.vstack([r[1] for r in records])
    y = np.vstack([r[2] for r in records])
    center,scale = x.mean(0),x.std(0).clip(.02)
    x = (x-center)/scale
    mean = y.mean(0)
    weights = np.linalg.solve(x.T@x+4*np.eye(x.shape[1]),x.T@(y-mean))
    return lambda samples: ((samples-center)/scale)@weights+mean


def evaluate(records,predictors):
    correlations,errors = defaultdict(list),defaultdict(list)
    for person,x,y in records:
        prediction = predictors[person%5](x)
        correlations[person].append([float(np.corrcoef(col,p)[0,1]) if col.std()>.008 and p.std()>1.e-6 else np.nan
                                     for col,p in zip(y.T,prediction.T)])
        errors[person].append(np.mean(np.abs(prediction-y),axis=0))
    by_person = np.array([np.nanmedian(v,axis=0) for v in correlations.values()])
    return dict(speakers=len(correlations),recordings=len(records),
                median_within_recording_correlation=np.nanmedian(by_person,axis=0).round(4).tolist(),
                mean_absolute_error=np.mean([np.mean(v,axis=0) for v in errors.values()],axis=0).round(4).tolist())


def mandarin(folders,predictors):
    seen = set()
    matched = defaultdict(list)
    for folder in folders:
        for path in sorted(folder.glob('*/pose.npz')):
            name = path.parent.name
            pid,actor,lang,start,end = name.split('_')
            emotion = next((e for limit,e in SCRIPT_ENDS if int(start)<=limit),None)
            grid = path.with_name('alignment.TextGrid')
            if lang!='2' or start!=end or name in seen or emotion not in ('fear','surprise') or not grid.is_file():
                continue
            x,rate = expression_track(path)
            mask = np.zeros(len(x),bool)
            for lo,hi,word in parse_textgrid_words(grid):
                if word.strip().lower() not in ('','sp','sil','spn','<unk>'):
                    mask[max(0,round(lo*rate)):min(len(x),round(hi*rate))] = True
            if mask.sum()<6:
                continue
            # An individual who recorded in both languages is absent from their decoder fit.
            values = predictors[int(pid)%5](x[mask]).clip(0.,1.)
            matched[actor,emotion].append(np.median(values,axis=0))
            seen.add(name)
    result = {}
    for person in sorted({p for p,_ in matched}):
        a,b = matched[person,'fear'],matched[person,'surprise']
        if a and b:
            result[person] = dict(fear_takes=len(a),surprise_takes=len(b),
                fear_minus_surprise=(np.median(a,axis=0)-np.median(b,axis=0)).round(5).tolist())
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--english',type=Path,required=True)
    parser.add_argument('--mandarin',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    english = pairs(args.english)
    estimators = {fold:decoder([r for r in english if r[0]%5!=fold]) for fold in range(5)}
    report = dict(channels=CHANNELS,english_out_of_person=evaluate(english,estimators),
                  mandarin_matched=mandarin(args.mandarin,estimators))
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')

