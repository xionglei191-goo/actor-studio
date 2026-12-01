"""Change only the two mouth-corner controls of the generated take, at matched value distributions."""
import copy

import numpy as np

from tools.solo_performance_study.films import review_window
from tools.solo_performance_study.tracking import FACE, WORK, read, write


def build():
    take=read(WORK/'take.json')
    first,n=review_window(take)
    packets=read(WORK/'performances.json')
    select=slice(first,first+n)
    baseline=[r['p'] for r in packets if r['tag'].startswith('generated-')][select]
    direct=[r['p'] for r in packets if r['tag'].startswith('direct-')][select]
    cols=[FACE.index('mouthSmile'+side) for side in ('Left','Right')]
    source=np.array([p['l2_face'] for p in direct])[:,cols]
    generated=np.array([p['l2_face'] for p in baseline])[:,cols]
    remapped=np.zeros_like(source)
    for side in range(2):
        if len(np.unique(generated[:,side]))!=n:
            raise ValueError('Cannot preserve ordinal timing uniquely in a tied control')
        order=generated[:,side].argsort()
        remapped[order,side]=np.sort(source[:,side])
        assert np.array_equal(order,np.argsort(remapped[:,side]))
    assert np.array_equal(np.sort(remapped,axis=0),np.sort(source,axis=0))
    rows=[]
    for mode,values in [('range',remapped),('timed',source)]:
        for i,p in enumerate(baseline):
            q=copy.deepcopy(p)
            for slot,v in zip(cols,values[i]):
                q['l2_face'][slot]=float(v)
            assert np.array_equal(np.delete(q['l2_face'],cols),np.delete(p['l2_face'],cols))
            assert all(q[k]==p[k] for k in p if k!='l2_face')
            rows.append(dict(tag=f'{mode}-{i:04d}',p=q))
    write(WORK/'mouth-only.json',rows)
    write(WORK/'mouth-design.json',dict(frames=n,changed=['mouthSmileLeft','mouthSmileRight'],
          identical_sorted_values=True,unique_input_values=[len(np.unique(col)) for col in generated.T],
          ranges={k:np.percentile(v,[10,90],axis=0).tolist() for k,v in [('generated',generated),('reference',source)]}))
    print('Prepared paired mouth-only jobs',len(rows),flush=True)


if __name__=='__main__':
    build()
