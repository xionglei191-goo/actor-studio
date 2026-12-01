"""Fit two small heads on distinct kinds of supervision and export portable weights."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from runtime.reaction_spec import STRIDE
from runtime.reaction_timing import load_timing
from runtime.reaction_turns import Head, acoustic_features, eligible
from training.train_reactions import write_json
from training.turn_training_data import CACHE, speech_examples, face_tracks


def average_precision(binary, scores):
    """Average precision at distinct score thresholds, including ties and rare positives."""
    order = np.argsort(-scores, kind="stable")
    positives = np.cumsum(binary[order], dtype=float)
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores)-1]
    hits = positives[ends]
    return float(np.sum(np.diff(np.r_[0, hits])*hits/(ends+1))/max(1, hits[-1]))


def recent_voice(x):
    return np.column_stack((np.ones(len(x)), x[:, [0,1,16,17,32,33,48,49]]))


def fit_voice_reference(x, targets):
    """A trained simple comparator using each speaker's present and recent voice activity."""
    design = recent_voice(x)
    def objective(coef):
        w = coef.reshape(design.shape[1], targets.shape[1])
        z = design @ w
        loss = (np.logaddexp(0, z)-targets*z).sum()/len(x) + .001*np.square(w[1:]).sum()/2
        grad = design.T@(expit(z)-targets)/len(x)
        grad[1:] += .001*w[1:]
        return loss, grad.ravel()
    fit = minimize(objective, np.zeros(design.shape[1]*targets.shape[1]), jac=True,
                   method="L-BFGS-B", options={"maxiter":180,"ftol":1e-10})
    return fit.x.reshape(design.shape[1],targets.shape[1])


def fit_head(x, y, weights, positive_weights, steps, seed):
    rng=np.random.default_rng(seed)
    weights=weights.astype("d")
    weights/=weights.sum()
    mean=np.average(x,axis=0,weights=weights).astype("f")
    scale=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=weights)),.07).astype("f")
    xt=torch.from_numpy(np.clip((x-mean)/scale,-6,6).astype("f"))
    yt=torch.from_numpy(y.astype("f"))
    pos=torch.tensor(positive_weights,dtype=torch.float32)
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(x.shape[1],32),nn.Tanh(),nn.Linear(32,y.shape[1]))
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.008)
    # Draw the complete sequence of minibatches once, from the corpus/actor-balanced measure.
    for ids in rng.choice(len(x),size=(steps,320),p=weights):
        logits=model(xt[ids])
        loss=F.binary_cross_entropy_with_logits(logits,yt[ids],pos_weight=pos)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    w,b,out,bias=[p.detach().numpy() for p in model.parameters()]
    return {k:v.tolist() for k,v in dict(mean=mean,scale=scale,w=w.T,b=b,out=out.T,
                                           bias=bias-np.log(positive_weights)).items()}


def floor_metrics(head, prior, part, voice_reference=None):
    x,y=speech_examples(part)
    pred=head(acoustic_features(x))
    persistence=np.column_stack((x[:,0:2],x[:,0:2],np.full(len(x),prior[-1])))
    scores={}
    for name,v in (("trained",pred),("training_prior",np.broadcast_to(prior,pred.shape)),("present_voice",persistence)):
        scores[name]=dict(brier=((y-v)**2).mean(axis=0).tolist(),
                          backchannel_ap=average_precision(y[:,-1],v[:,-1]))
    if voice_reference is not None:
        p=expit(recent_voice(x)@voice_reference)
        scores["trained_recent_voice"]=dict(brier=((y-p)**2).mean(axis=0).tolist(),
                                            backchannel_ap=average_precision(y[:,-1],p[:,-1]))
    return dict(windows=len(x),backchannel_positive_windows=int(y[:,-1].sum()),scores=scores)


def reaction_examples(tracks,floor):
    from collections import Counter
    actors=Counter((t.source,t.actor) for t in tracks)
    nactors=Counter(source for source,actor in actors)
    data=[]
    for t in tracks:
        tick=STRIDE*np.arange(len(t.x))+1
        idx=tick.clip(0,len(t.valid)-1)
        good=eligible(t.x) & t.valid[idx] & (tick+STRIDE<len(t.valid))
        # Acoustic hop just finished. One prediction covers the next 133 ms of measured onsets.
        start=t.events[:,0]
        positive=np.searchsorted(start,tick+STRIDE) > np.searchsorted(start,tick,side="left")
        stable=t.quiet[idx] & ~positive
        x=acoustic_features(t.x[good])
        if not len(x):
            continue
        y=np.column_stack((positive[good],stable[good])).astype("f")
        w=np.full(len(x),1/(len(x)*actors[t.source,t.actor]*nactors[t.source]))
        data.append((np.column_stack((x,floor(x))),y,w))
    return [np.concatenate(a) for a in zip(*data)]


def train():
    torch.set_num_threads(2)
    x,y=speech_examples("train")
    floor_weights=fit_head(acoustic_features(x),y,np.ones(len(y)),np.array([1,1,1,1,5.]),680,193)
    floor=Head(floor_weights,84,5)
    prior=y.mean(axis=0)
    feats,events,w=reaction_examples(face_tracks("train"),floor)
    rate=float(np.average(events[:,0],weights=w))
    pos=np.array([min(9.,(1-rate)/max(rate,.001)),1.4])
    face=fit_head(feats,events,w,pos,700,247)
    ablation=fit_head(feats[:,:84],events,w,pos,700,247)
    cfg=dict(format=1,small_sha256=load_timing()["small_sha256"],floor=floor_weights,face=face,
             operating_point=dict(gain=1.,rest_frames=8,contrast=.5,still_power=1.,event_prior=rate),
             forecast_labels=["peer_0_400ms","own_0_400ms","peer_400_1200ms","own_400_1200ms","own_backchannel_0_767ms"])
    write_json(CACHE/"candidate.json",cfg)
    write_json(CACHE/"face-acoustic-only.json",ablation)
    write_json(CACHE/"floor-train.json",dict(training_prior=prior.tolist(),windows=len(y),
               face_windows=len(events),face_weighted_prior=rate,
               validation=floor_metrics(floor,prior,"dev")))
    print("turn windows",len(y),"response windows",len(events),"event prior",rate,flush=True)


if __name__=="__main__":
    train()
