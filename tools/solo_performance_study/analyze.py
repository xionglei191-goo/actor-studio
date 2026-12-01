"""Measure the final pictures on the common audio clock and check the controlled interventions."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.measure_emotional_speech import face_geometry
from tools.solo_performance_study.films import POLLS, MOUTH, assignment, review_window
from tools.solo_performance_study.prepare import clock_score
from tools.solo_performance_study.tracking import WORK, REPORT, ROOT, FACE, read, write, track


def signals(path):
    with np.load(path) as data:
        xy,face,rot=(data[k] for k in ('xy','face','rot'))
        region=face_geometry(xy,mediapipe=True)
    eyes=(xy[:,[33,263]]+xy[:,[133,362]])*.5
    axis=eyes[:,1]-eyes[:,0]
    distance=np.linalg.norm(axis,axis=1)
    down=np.stack([-axis[:,1],axis[:,0]],axis=1)/distance[:,None]
    def height(landmarks):
        # Vertical height in the face plane relative to the nose, scaled by eye distance.
        return np.einsum('ij,ij->i',xy[:,2]-xy[:,landmarks].mean(1),down)/distance
    rotation=Rotation.from_matrix(rot)
    angles=(rotation*rotation.mean().inv()).as_rotvec(degrees=True)
    return dict(inner_brow=region[:,0],outer_brow=region[:,1],eye_opening=region[:,3],
        corner_height=height([61,291]),cheek_height=height([50,280]),lip_width=region[:,4],
        lip_gap=region[:,5],smile=face[:,[FACE.index('mouthSmile'+s) for s in ('Left','Right')]].mean(1),
        head_pitch=angles[:,0],head_yaw=angles[:,1],head_roll=angles[:,2],head=angles)


def corr(a,b):
    a=a-a.mean(axis=0); b=b-b.mean(axis=0)
    div=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/div) if div>1.e-10 else None


def span(a):
    return float(np.linalg.norm(np.diff(np.percentile(a,[10,90],axis=0),axis=0)))


def geometry_score(ref,pred):
    a,b=span(ref),span(pred)
    return dict(source_span=a,render_span=b,ratio=b/a if a>1.e-7 else None,
                corr_same_time=corr(ref,pred),corr_shift_half=corr(ref,np.roll(pred,len(pred)//2,axis=0)))


def scan(mode, clock_dir):
    key=assignment()
    path=REPORT/('真人原声.mp4' if mode=='reference' else key[mode]+'.mp4')
    film_hash=hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    dst=WORK/('screen-'+mode+'-'+film_hash+'.npz')
    track(path,dst)
    result=dict(tracking=dst.name,n=len(np.load(dst)['seconds']))
    if mode in ('reference','direct','generated'):
        result['clock']=clock_score(path,WORK/'review.wav',clock_dir)
    write(WORK/('scan-'+mode+'.json'),result)
    print(mode,result.get('clock',{}).get('audio_minus_video_frames'),result['n'],flush=True)


def inputs(n,first):
    packets=read(WORK/'performances.json')
    raw={k:[] for k in POLLS}
    for row in packets:
        mode,i=row['tag'].split('-')
        if first<=int(i)<first+n:
            raw[mode].append(row['p'])
    slots=[i for i,v in enumerate(FACE) if v.startswith('brow')]
    max_unintended=0.
    for mode in ('reduced','delayed'):
        for base,other in zip(raw['direct'],raw[mode],strict=True):
            d=np.asarray(base['l2_face'])-other['l2_face']
            d[slots]=0
            max_unintended=max(max_unintended,float(np.max(abs(d))))
            assert other['l3_organs']==base['l3_organs'] and other['clock']==base['clock']
            assert all(q==other['l1_body'][k] for k,q in base['l1_body'].items() if k!='Head')
    assert max_unintended==0
    out={}
    for name,indices in dict(brow=slots,smile_cheek=[FACE.index(x+s) for x in ('mouthSmile','cheekSquint') for s in ('Left','Right')],
                             jaw=[FACE.index('jawOpen')]).items():
        arr={k:np.array([p['l2_face'] for p in poses])[:,indices] for k,poses in raw.items()}
        out[name]={k:geometry_score(arr['direct'],a) for k,a in arr.items()}
    neutral=Rotation.from_quat(read(ROOT/'web/neutral.json')['Head'])
    head={}
    for k,poses in raw.items():
        rot=Rotation.from_quat([p['l1_body']['Head'] for p in poses])*neutral.inv()
        head[k]=(rot*rot.mean().inv()).as_rotvec(degrees=True)
    out['head']={k:geometry_score(head['direct'],h) for k,h in head.items()}
    return out


def summary():
    take=read(WORK/'take.json')
    first,n=review_window(take)
    scans={k:read(WORK/('scan-'+k+'.json')) for k in ('reference',*POLLS,*MOUTH)}
    tracks={k:signals(WORK/d['tracking']) for k,d in scans.items()}
    films={k:read(WORK/(k+'-film.json')) for k in scans}
    if len({d['decoded_audio_sha256'] for d in films.values()})!=1:
        raise ValueError('Audio differs between review films')
    assert all(d['n']==n for d in scans.values())
    renders=read(WORK/'frames-performances/result.json')
    if renders['error'] or renders['images']!=4*take['frames']:
        raise ValueError('Incomplete stage result')
    extra=read(WORK/'frames-mouth-only/result.json')
    if extra['error'] or extra['images']!=2*n or extra['camera'] != renders['camera']:
        # Native transform strings include a transient pointer; compare actual pose text.
        cam = dict(extra['camera'])
        expected = dict(renders['camera'])
        cam['pose']=cam['pose'].split('{rotation:',1)[-1]
        expected['pose']=expected['pose'].split('{rotation:',1)[-1]
        if extra['error'] or extra['images']!=2*n or cam!=expected:
            raise ValueError('Follow-up stage or camera mismatch')
    measures={key:{k:geometry_score(tracks['reference'][key],tracks[k][key]) for k in (*POLLS,*MOUTH)}
              for key in tracks['reference']}
    clock={k:d['clock'] for k,d in scans.items() if 'clock' in d}
    screening=read(WORK/'screen.json')
    ranking=next(i for i,v in enumerate(screening['rows'],1) if v['id']==take['id'])
    left_corner={}
    for k in ('direct','generated','range','timed'):
        receipt=extra if k in MOUTH else renders
        rows=[r for r in receipt['readback'] if r[0].startswith(k+'-')]
        if k not in MOUTH:
            rows=rows[first:first+n]
        left_corner[k]=np.array([r[2] for r in rows])
    native_checks={k:dict(percentiles=np.percentile(v,[10,90]).tolist(),
                          corr_to_direct=corr(left_corner['direct'],v)) for k,v in left_corner.items()}
    speaker=take['id'].split('_')[0]
    output=dict(take=take,review_first_frame=first,review_frames=n,duration_s=n/30,rendered_images=renders['images'],
        mouth_only_images=extra['images'],mouth_only_design=read(WORK/'mouth-design.json'),native_left_corner=native_checks,
        camera=renders['camera'],source_rank=ranking,screened=screening['files'],valid=screening['valid'],
        selected_speaker_ranks=[i for i,r in enumerate(screening['rows'],1) if r['id'].split('_')[0]==speaker],
        speakers=len({r['id'].split('_')[0] for r in screening['rows']}),measurements=measures,input_comparison=inputs(n,first),
        clocks=clock,films=films,blind_key=assignment(),human_ratings=0)
    for k in ('single-speaker','review-ui-check','pair-receipt'):
        p=WORK/(k+'.json')
        if p.is_file():
            output[k]=read(p)
    write(REPORT/'技术复核.json',output)
    with (REPORT/'逐帧测量.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out)
        keys=[k for k in tracks['reference'] if k!='head']
        writer.writerow(['seconds','condition',*keys])
        for i in range(n):
            for k,arr in tracks.items():
                writer.writerow([f'{i/30:.4f}',k,*[f'{arr[key][i]:.6f}' for key in keys]])
    print(n,'frames per film across',len(films),'videos; verified identical decoded audio.',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('reference',*POLLS,*MOUTH,'summary'))
    ap.add_argument('--clock-dir',type=Path,default=Path('F:/colab/emotiontalk-full-20261129/round2/clock-reference'))
    args=ap.parse_args()
    if args.mode=='summary':
        summary()
    else:
        scan(args.mode,args.clock_dir)
