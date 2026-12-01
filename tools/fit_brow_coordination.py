"""Fit speaking brow coordination from within-actor emotion contrasts and measured rig responses."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from runtime.rig import FACE
from tools.measure_emotional_speech import actor_split, paired_recordings

AXES = ('browInnerUp', 'browOuterUp', 'browDown')
REGIONS = ('inner_minus_outer_height', 'inner_brow_spacing')
EMOTIONS = ('fear', 'surprise')
PHASES = ('preparing', 'first_voice', 'releasing')
# Only these two previously measured performances calibrate the character.
CALIBRATION = ('h-1', 'v-2')
GROUPS = [[FACE.index(name)] if name in FACE else [FACE.index(name+s) for s in ('Left','Right')] for name in AXES]


def brow_geometry(regions):
    return np.stack((regions[...,0]-regions[...,1], regions[...,2]), axis=-1)


def targets(report):
    paired = defaultdict(dict)
    for meta, displacement in paired_recordings(report):
        if (meta['emotion'] in EMOTIONS and meta['intensity'] == 2 and meta['sentence'] == 1
                and actor_split(meta['actor']) == 'train'):
            paired[meta['actor'], meta['repetition']][meta['emotion']] = brow_geometry(displacement[[0,1,7]])
    actors = defaultdict(list)
    for (actor, _), pair in paired.items():
        if all(emotion in pair for emotion in EMOTIONS):
            actors[actor].append(pair['fear']-pair['surprise'])
    actor_medians = np.stack([np.nanmedian(rows,axis=0) for rows in actors.values()])
    return sorted(actors), np.nanmedian(actor_medians,axis=0), np.nanmedian(abs(actor_medians-np.nanmedian(actor_medians,axis=0)),axis=0)


def features(x):
    inner,outer,down = x.T
    return np.column_stack((np.ones(len(x)), inner,outer,down,inner**2,outer**2,down**2,
                            inner*outer,inner*down,outer*down,np.minimum(inner,down)))


def fit_rig(sweep):
    inputs,observed = [],[]
    for label,row in sweep['rows'].items():
        match = re.fullmatch(r'front-i(\d+)-o(\d+)-d(\d+)',label)
        if match is None:
            continue
        inputs.append([int(v)/100 for v in match.groups()])
        observed.append(brow_geometry(np.array(row['geometry'])))
    x = features(np.array(inputs))
    y = np.array(observed)
    reg = np.diag([1.e-8]+[.0005]*(x.shape[1]-1))
    coeff = np.linalg.solve(x.T@x+reg,x.T@y)
    return coeff,np.sqrt(np.mean((x@coeff-y)**2,axis=0))


def fit(human, native_before, native_after, screen_before, frames):
    people,target,dispersion = targets(human)
    original,old_error = fit_rig(native_before)
    revised,new_error = fit_rig(native_after)
    packets = {r['label']:np.asarray(r['packet']['l2_face']) for r in frames['samples']}
    start,lift,release = [],[],[]
    for case in CALIBRATION:
        for phase in PHASES:
            for emotion in EMOTIONS:
                key = f'front-{case}-{emotion}-{phase}'
                values = [packets[key][ix] for ix in GROUPS]
                start.append([v.mean() for v in values])
                lift.append([1.-v.max() for v in values])
                release.append([v.min() for v in values])
    start,lift,release = map(np.asarray,(start,lift,release))
    observed = np.stack([brow_geometry(np.asarray(screen_before['rows'][f'front-{case}-{emo}-{ph}']['geometry']))
                         for case in CALIBRATION for ph in PHASES for emo in EMOTIONS])
    # The pre-roll only exposes part of the face prepared for the opening, and a released gesture decays.
    # These are studio transfer gains at the three sample times. Only paired actors set the desired shape.
    gain = np.tile(np.repeat([.43,.68,.49],len(EMOTIONS)),len(CALIBRATION))[:,None]
    std = np.maximum(dispersion,[.023,.012])
    def contrast(weights):
        drive = gain*np.tile(weights.reshape(2,3),(len(CALIBRATION)*len(PHASES),1))
        x = start+np.maximum(drive,0.)*lift+np.minimum(drive,0.)*release
        geometries = observed+features(x)@revised-features(start)@original
        results = geometries.reshape(len(CALIBRATION),len(PHASES),2,2)
        return results[:,:,0]-results[:,:,1]
    def loss(weights):
        # Bounded effort and the actor dispersion prevent a single expression tail from dominating.
        return np.r_[((contrast(weights)-target)/std).ravel(), .23*weights]
    fit = least_squares(loss,np.zeros(6),bounds=(-.98,.98))
    weights = fit.x.reshape(2,3).round(4)
    asset = dict(channels=list(AXES),signed_excursion={e:v.tolist() for e,v in zip(EMOTIONS,weights)})
    return asset,dict(train_actors=people,calibration_cases=CALIBRATION,phases=PHASES,regions=REGIONS,
                      human_paired_median=target.tolist(),human_mad=dispersion.tolist(),
                      rig_rmse_before=old_error.tolist(),rig_rmse_after=new_error.tolist(),
                      predicted_after=contrast(weights).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('human','old-sweep','new-sweep','screen','frames','output','report'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    read=lambda p:json.loads(p.read_text(encoding='utf8'))
    asset,report=fit(*map(read,(args.human,args.old_sweep,args.new_sweep,args.screen,args.frames)))
    args.output.write_text(json.dumps(asset,indent=2,allow_nan=False)+'\n',encoding='utf8')
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')

