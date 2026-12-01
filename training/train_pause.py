"""Fit the pause hazard, observed stillness and coordinated movement marks from disjoint training actors."""
import hashlib

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import expit, logit

from runtime.reaction_pause import FAMILIES, MotorHistory, Projection
from runtime.reaction_spec import BODY_LIMIT, STRIDE
from runtime.reaction_turns import PATH as TURN_PATH
from training.pause_features import CACHE, prepare_row, sources, tracks
from training.train_listener_timing import intervals
from training.train_reactions import write_json


BODY_SCALE=np.array([.10,.08])  # Head/neck and collar excursion, in radians at saturation.


def project(x,y,weights,penalty):
    weight=np.asarray(weights,dtype=float)
    if weight.ndim==1:
        weight=np.broadcast_to(weight[:,None],y.shape)
    present=np.isfinite(y)
    weight=weight*present
    y=np.nan_to_num(y)
    if np.any(weight.sum(0)<=0):
        raise ValueError("Missing supervision for a pause output")
    mean=np.average(x,axis=0,weights=weight[:,0])
    scale=np.maximum(.04,np.average((x-mean)**2,axis=0,weights=weight[:,0])**.5)
    z=np.clip((x-mean)/scale,-5,5)
    weight=weight/weight.sum(0)
    prior=(weight*y).sum(0).clip(.0001,.9999)
    initial=np.zeros((z.shape[1]+1,y.shape[1]))
    initial[-1]=logit(prior)
    def loss(theta):
        v=theta.reshape(initial.shape)
        f=z@v[:-1]+v[-1]
        g=weight*(expit(f)-y)
        cost=(weight*(np.logaddexp(0,f)-y*f)).sum()+penalty*(v[:-1]**2).sum()/2
        grad=np.vstack((z.T@g+penalty*v[:-1],g.sum(0)))
        return cost,grad.ravel()
    fit=minimize(loss,initial.ravel(),jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-11})
    if not fit.success:
        raise ValueError(fit.message)
    result=fit.x.reshape(initial.shape)
    return dict(mean=mean.tolist(),scale=scale.tolist(),w=result[:-1].tolist(),bias=result[-1].tolist())


def samples(t):
    n=len(t.flags)
    starts=t.events[:,0].astype(int)
    ends=t.events[:,2].astype(int)
    # Only previous, completed quiet actions are visible to the motor state.
    pause=t.eligible[np.maximum(0,starts-1)]
    past=np.flatnonzero(pause)[np.argsort(ends[pause])]
    cursor=0
    motor=MotorHistory()
    x,y,mark,ages=[],[],[],[]
    for hop in np.flatnonzero(t.eligible[::STRIDE])*STRIDE:
        while cursor<len(past) and ends[past[cursor]]<=hop:
            i=past[cursor]
            motor.finish(ends[i],t.family[i])
            cursor+=1
        a,b=hop+1,hop+1+STRIDE
        if b+15>n or not t.valid[a:b].all():
            continue
        i=np.searchsorted(starts,a)
        positive=i<len(starts) and starts[i]<b and pause[i]
        future_own=t.flags[a:a+15,1].any()
        stable=t.still[a:b].all()
        x.append(np.r_[t.state[hop//STRIDE],motor.vector(hop)])
        y.append((float(positive),float(stable),float(future_own)))
        target=np.full(6,np.nan)
        if positive:
            target[:4]=np.arange(4)==t.family[i]
            target[4:]=np.clip(t.body[i]/BODY_SCALE,0,1)
        mark.append(target)
        ages.append(t.ages[hop])
    return (np.asarray(x),np.asarray(y),np.asarray(mark),ages)


def posture_errors(pose,face,flags):
    seconds=np.array([.15,.3,.6,1,1.5,2.,3.,4.,6.])
    error=np.zeros((2,len(seconds)))
    count=0
    signals=(pose,face)
    neutral=[np.median(signal,axis=0) for signal in signals]
    for a,b in intervals(~flags.any(axis=1)):
        stop=min(b,a+90,len(pose),len(face))
        if a<1 or stop-a<8:
            continue
        lag=np.arange(4,stop-a,4)
        decay=np.exp(-(1+lag[:,None])/(30*seconds))
        for i,signal in enumerate(signals):
            initial=signal[a-1]-neutral[i]
            actual=signal[a+lag]-neutral[i]
            # Per-pause loss limits the influence of long silences and high-variance joints.
            error[i]+=np.mean(abs(actual[:,None,:]-decay[:,:,None]*initial),axis=(0,2))
        count+=1
    return seconds,error,count


def curves():
    examples=[[] for _ in FAMILIES]
    retention_loss=np.zeros((2,9))
    pauses=0
    for row in sources():
        if row["source"]!="interact" or row["part"]!="train":
            continue
        with np.load(prepare_row(row)) as z:
            for role in ("0","1"):
                pose=z["pose"+role].reshape(-1,21)
                face=z["face"+role]
                seconds,err,num=posture_errors(pose,face,z["flags"+role])
                retention_loss+=err
                pauses+=num
                for e,family,intensity in zip(z["events"+role],z["family"+role],z["body"+role]):
                    a,peak,end=map(int,e[:3])
                    b=min(len(pose),len(face),end+9)
                    if b-a<10 or not np.isfinite(intensity).all():
                        continue
                    body=pose[a:b]-pose[a]
                    facial=face[a:b]-face[a]
                    length=len(body)
                    t=np.arange(length)
                    # Remove the end-point drift while preserving the measured order of local peaks.
                    body-=np.linspace(0,1,length)[:,None]*body[-1]
                    facial-=np.linspace(0,1,length)[:,None]*facial[-1]
                    level=gaussian_filter1d(facial,1.65,axis=0,mode="nearest")
                    residual=facial-level
                    raw=np.column_stack((np.clip(body/BODY_LIMIT,-.48,.48),np.clip(level,-.20,.20),
                                          np.clip(residual,-.035,.035)))
                    fade=np.minimum(1,np.minimum(t,length-1-t)/2)
                    raw*=fade[:,None]
                    phase=np.linspace(0,length-1,17)
                    path=np.stack([np.interp(phase,t,v) for v in raw.T],axis=1)
                    examples[int(family)].append((path,length,np.clip(intensity/BODY_SCALE,0,1)))
    variants=[]
    for family,items in enumerate(examples):
        paths,lengths,power=map(np.asarray,zip(*items))
        # Signed target-rig directions and co-occurring high/low head and collar movement.
        descriptor=np.c_[paths[:,[5,10],:36].reshape(len(paths),-1),power]
        descriptor/=descriptor.std(axis=0).clip(.025)
        _,groups=kmeans2(descriptor,min(4,len(items)),minit="++",seed=73+family,iter=40)
        for cluster in np.unique(groups):
            keep=groups==cluster
            subset=paths[keep]
            middle=subset.mean(0)
            # Use a measured medoid to avoid cancelling left/right movements in a mean.
            medoid=np.argmin(np.mean(((subset-middle)/np.maximum(.018,paths.std((0,1))))**2,axis=(1,2)))
            curve=.65*subset[medoid]+.35*middle
            variants.append(dict(family=family,frames=int(np.median(lengths[keep])),
                                 examples=int(keep.sum()),body_intensity=np.mean(power[keep],0).round(5).tolist(),
                                 curve=curve.round(6).tolist()))
    return variants,seconds[retention_loss.argmin(axis=1)].tolist(),pauses


def fit():
    blocks=[]
    actor_counts={}
    for t in tracks("train"):
        x,y,m,a=samples(t)
        if not len(x):
            continue
        key=(t.source,t.actor)
        blocks.append((x,y,m,a,key))
        actor_counts[key]=actor_counts.get(key,0)+len(x)
    x,y,m=[np.concatenate([r[i] for r in blocks]) for i in range(3)]
    ages=np.concatenate([r[3] for r in blocks])
    # Inverse square root exposure limits dominance by unusually long silent roles.
    weights=np.concatenate([np.full(len(r[0]),1/np.sqrt(actor_counts[r[4]])) for r in blocks])
    onset=project(x,y,weights,.018)
    use=np.isfinite(m[:,0])
    prep=Projection(onset,3)(x[use])[:,2]
    mark=project(np.c_[x[use],prep],m[use],weights[use],.045)
    variants,retention,postures=curves()
    result=dict(format=1,turn_sha256=hashlib.sha256(TURN_PATH.read_bytes()).hexdigest(),onset=onset,mark=mark,
                rest_frames=6,supported_gap_frames=int(max(30,np.percentile(ages,95))),
                retention_seconds=retention,variants=variants,operating=dict(gain=1.,stable_power=1.),
                fit=dict(eligible_slots=len(x),positive_slots=int(use.sum()),body_supervised=int(np.isfinite(m[:,4]).sum()),
                         actors_with_slots=len(actor_counts),posture_intervals=postures,
                         trajectory_examples=sum(v["examples"] for v in variants)))
    write_json(CACHE/"candidate.json",result)
    print(result["fit"],retention,flush=True)


if __name__=="__main__":
    fit()
