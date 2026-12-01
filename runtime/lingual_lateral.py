"""Tongue-side opening relative to the palate during Mandarin coronal speech gestures."""
import numpy as np

from runtime.features import AUDIO_DIM
from runtime.lingual_onsets import APICAL_CONTEXTS, SCHEDULE_WIDTH

LATERAL_INPUTS = 4*APICAL_CONTEXTS + SCHEDULE_WIDTH + 3*20


def relative_curves(table):
    # The four-channel base already follows the vowel. Center the nasal/lateral correction
    # at their shared midpoint for that vowel; its units are still speaker-standardized.
    curves = table.reshape(2,4,-1)
    center = curves[:,:,curves.shape[-1]//2].mean(axis=0)
    return (curves-center[None,:,None]).reshape(table.shape)


def lateral_features(windows, phon):
    from runtime.phonetics import CENTER_POS, OFFSETS
    frames = np.asarray(windows,dtype=np.float32).reshape(-1,len(OFFSETS),AUDIO_DIM)
    oral = frames[:,[CENTER_POS-2,CENTER_POS,CENTER_POS+2]]
    bands = oral[:,:,:64].reshape(len(frames),3,16,4).mean(axis=-1)
    level = bands.mean(axis=-1,keepdims=True)
    sound = np.concatenate((bands-level,level,oral[:,:,64:]),axis=-1)
    def cue(key,width):
        value = phon.get(key)
        return value if value is not None else np.zeros((len(frames),width),dtype="f")
    return np.column_stack((cue("apical_context",4*APICAL_CONTEXTS),
                            cue("apical_landmarks",SCHEDULE_WIDTH),sound.reshape(len(frames),60)))


def lateral_prediction(features, weights):
    x = ((features-weights["lateral_mean"])/weights["lateral_scale"]).clip(-6.,6.)
    h = np.tanh(np.einsum("nf,fh->nh",x,weights["lateral_w1"],optimize=False) + weights["lateral_b1"])
    out = np.einsum("nh,hc->nc",h,weights["lateral_w2"],optimize=False) + weights["lateral_b2"]
    logits = out[:,:APICAL_CONTEXTS]
    prob = np.exp(logits-logits.max(axis=1,keepdims=True))
    prob /= prob.sum(axis=1,keepdims=True)
    # Confirmed syllable clocks carry the identity of the planned initial. The single-syllable
    # path has only a script clock and no phrase landmarks. Both taper to acoustic inference.
    scheduled = features[:,:4*APICAL_CONTEXTS].reshape(-1,APICAL_CONTEXTS,4)
    landmarks = features[:,4*APICAL_CONTEXTS:4*APICAL_CONTEXTS+SCHEDULE_WIDTH]
    single = ~landmarks.any(axis=1)
    identity = np.maximum(scheduled[:,:,1],scheduled[:,:,0]*single[:,None])
    strength = identity.max(axis=1,keepdims=True)
    prior = identity / np.maximum(identity.sum(axis=1,keepdims=True),1.e-8)
    prob = prob*(1.-strength) + prior*strength
    phase = 1./(1.+np.exp(-out[:,-1].clip(-35.,35.)))
    curves = relative_curves(weights["lateral_curves_z"])
    coordinate = phase*(curves.shape[1]-1)
    start = np.minimum(coordinate.astype(int),curves.shape[1]-2)
    fraction = coordinate-start
    interpolated = curves[:,start] + (curves[:,start+1]-curves[:,start])*fraction
    z = np.einsum("nc,cn->n",prob,interpolated,optimize=False).astype("f")
    return z,prob,phase


def lateral_gesture(windows, phon, apical, weights):
    if "lateral_w1" not in weights or not np.any(apical):
        return np.zeros_like(apical)
    z,_,_ = lateral_prediction(lateral_features(windows,phon), weights)
    # Published aperture is speaker-standardized. The portrait supplies its own physical range.
    return (apical * z.clip(-1.,1.)).astype("f")
