"""Four intraoral Mandarin speech controls inferred from acoustic context and measured EMA motion."""
from functools import lru_cache
from configparser import ConfigParser

import numpy as np

from runtime.mandarin_kinematics import acoustic_evidence
from runtime.lingual_onsets import FRAME_WIDTH, clock_evidence, clock_trajectory, onset_posterior
from runtime.lingual_lateral import LATERAL_INPUTS
from runtime.phonetics import CENTER_POS, OFFSETS, TONGUE_NAMES, _hydrostat_constrain
from runtime.features import AUDIO_DIM
from runtime.rig import FACE, ROOT


def motion_evidence(windows, prior, gate):
    """Preserve short spectral changes near the consonant, using the existing audio window."""
    frames = np.asarray(windows, dtype=np.float32).reshape(-1, len(OFFSETS), AUDIO_DIM)
    selected = frames[:, [CENTER_POS-2, CENTER_POS, CENTER_POS+2], :64].reshape(-1, 3, 16, 4)
    slopes = (selected[..., 2:].mean(axis=-1) - selected[..., :2].mean(axis=-1)).reshape(len(frames), 48)
    gate = np.asarray(gate, dtype=np.float32).reshape(-1)
    # Keep brief unvoiced constrictions between voiced frames. Digital silence has level -3.
    neighbourhood = frames[:, CENTER_POS-1:CENTER_POS+2, 64].max(axis=1)
    support = np.maximum(gate, ((neighbourhood + 1.15) / .85).clip(0., 1.))
    return np.column_stack((acoustic_evidence(frames), slopes, prior, gate)), support


def contact_evidence(evidence, hidden):
    return np.column_stack((hidden, evidence[:,CENTER_POS*19:CENTER_POS*19+16], evidence[:,-5:]))


class MandarinTongueMotion:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.version = data["version"].item()
            if self.version not in (1, 2, 3, 4) or tuple(data["channels"]) != tuple(TONGUE_NAMES):
                raise ValueError("Incompatible Mandarin tongue model or channel order")
            inputs, hidden = (209, 32) if self.version == 1 else (262, 40)
            shapes = {"mean": (inputs,), "scale": (inputs,), "w1": (inputs,64), "b1": (64,),
                      "w2": (64,hidden), "b2": (hidden,), "w3": (hidden,4), "b3": (4,)}
            if self.version >= 2:
                shapes.update(contact_w=(61,), contact_b=(), contact_limits=(2,))
                if "contact_audio_full" in data:
                    shapes["contact_audio_full"] = ()
            if self.version >= 3:
                indices = np.asarray(data["clock_indices"])
                full = np.arange(46)
                lite = np.r_[0:19,40:46]
                if indices.dtype.kind not in "iu" or not (np.array_equal(indices,full) or np.array_equal(indices,lite)):
                    raise ValueError("Invalid tongue timing input channels")
                shapes.update(clock_mean=(len(indices),), clock_scale=(len(indices),), clock_w1=(len(indices),32),
                              clock_b1=(32,), clock_w2=(32,), clock_b2=())
                if "clock_calibration" in data:
                    shapes["clock_calibration"] = (2,)
                if np.array_equal(indices, full):
                    shapes.update(onset_mean=(FRAME_WIDTH,), onset_scale=(FRAME_WIDTH,),
                                  onset_frame_w=(FRAME_WIDTH,40), onset_frame_b=(40,),
                                  onset_time_w=(len(OFFSETS)*40,80), onset_time_b=(80,),
                                  onset_readout_w=(80,21), onset_readout_b=(21,))
            if self.version == 4:
                shapes.update(lateral_mean=(LATERAL_INPUTS,), lateral_scale=(LATERAL_INPUTS,),
                              lateral_w1=(LATERAL_INPUTS,32),lateral_b1=(32,),
                              lateral_w2=(32,9),lateral_b2=(9,),lateral_curves_z=(8,11))
            signed_keys = {k for k in data.files if k.startswith("signed_")}
            if signed_keys:
                expected = {"signed_" + k for k in ("mean", "scale", "w1", "b1", "w2", "b2", "w3", "b3")}
                if signed_keys != expected:
                    raise ValueError("Incomplete signed tongue-height model")
                shapes.update(signed_mean=(209,), signed_scale=(209,), signed_w1=(209,64), signed_b1=(64,),
                              signed_w2=(64,32), signed_b2=(32,), signed_w3=(32,), signed_b3=())
            self.weights = {k: np.asarray(data[k], dtype=np.float32) for k in shapes}
        if any(w.shape != shapes[k] or not np.isfinite(w).all() for k, w in self.weights.items()):
            raise ValueError("Invalid Mandarin tongue weights")
        if any((v <= 0).any() for k,v in self.weights.items() if k.endswith("scale")):
            raise ValueError("Invalid acoustic normalization")
        if self.version >= 3:
            self.weights["clock_indices"] = indices.astype(np.intp)
            if "clock_calibration" in self.weights and self.weights["clock_calibration"][1] <= 0.:
                raise ValueError("Tongue timing calibration must preserve the order of strengths")
        if self.version >= 2 and not np.all((self.weights["contact_limits"] > .015) & (self.weights["contact_limits"] < 1.)):
            raise ValueError("Invalid tongue contact probability calibration")
        if "contact_audio_full" in self.weights:
            if not self.weights["contact_limits"][1] < self.weights["contact_audio_full"] <= 1.:
                raise ValueError("Invalid audio-only tongue contact range")

    def tip_height_mm(self, windows):
        """Predict tongue-tip height relative to the lower incisor and the speaker's relaxed position."""
        w = self.weights
        if "signed_w1" not in w:
            return None
        frames = np.asarray(windows, dtype=np.float32).reshape(-1, len(OFFSETS), AUDIO_DIM)
        h = ((acoustic_evidence(frames) - w["signed_mean"]) / w["signed_scale"]).clip(-5., 5.)
        for layer in ("1", "2"):
            h = np.maximum(0., np.einsum("nf,fh->nh", h, w["signed_w"+layer], optimize=False) + w["signed_b"+layer])
        height = np.einsum("nf,f->n", h, w["signed_w3"], optimize=False) + w["signed_b3"]
        # Release to rest during silence. The input is the same acoustic frame that drove the jaw.
        support = ((frames[:,CENTER_POS,64] + 1.70) / .90).clip(0.,1.)
        return height.clip(-8.,8.) * support

    def hidden(self, evidence):
        w = self.weights
        h = ((evidence - w["mean"]) / w["scale"]).clip(-5., 5.)
        for layer in ("1", "2"):
            h = np.maximum(0., np.einsum("nf,fh->nh", h, w["w"+layer], optimize=False) + w["b"+layer])
        return h

    def readout(self, hidden):
        return (np.einsum("nf,fh->nh", hidden, self.weights["w3"], optimize=False) + self.weights["b3"]).clip(0., 1.)

    def predict(self, evidence):
        return self.readout(self.hidden(evidence))

    def from_evidence(self, evidence, prior, gate):
        measured = self.predict(evidence) * np.asarray(gate).reshape(-1, 1)
        if self.version == 1:
            return _hydrostat_constrain(.80 * measured + .20 * prior).astype(np.float32)
        return _hydrostat_constrain(.90 * measured + .10 * prior).astype(np.float32)

    def estimate(self, windows, phon):
        prior, gate = phon["tongue4"], phon["speech_gate"]
        if self.version == 1:
            return self.from_evidence(acoustic_evidence(windows), prior, gate), np.zeros(len(prior), dtype="f")
        evidence, support = motion_evidence(windows, prior, gate)
        h = self.hidden(evidence)
        tongue = _hydrostat_constrain(.90*self.readout(h)*support[:,None] + .10*prior).astype("f")
        p = self.contact_probability(evidence, h)
        window = phon.get("apical_window")
        if window is None:
            return tongue, self.observed_contact(p, support)
        if self.version >= 3 and "apical_landmarks" in phon:
            if not phon["apical_landmarks"][:,:15].any():
                return tongue, np.zeros(len(tongue),dtype=np.float32)
            posterior = (onset_posterior(windows,self.weights) if "onset_frame_w" in self.weights else
                         np.zeros((len(tongue),21),dtype=np.float32))
            inputs = clock_evidence(windows,phon,p,posterior)
            return tongue, clock_trajectory(inputs,support,self.weights)
        full = self.weights["contact_limits"][0]
        acoustic = ((p-.015)/(full-.015)).clip(0.,1.)
        scheduled = window * (.45 + .55*acoustic)
        amount = np.maximum(scheduled, acoustic * phon["apical_candidate"])
        return tongue, (support * amount * amount * (3.-2.*amount)).astype("f")

    def observed_contact(self, probability, support):
        floor = self.weights["contact_limits"][1]
        full = self.weights.get("contact_audio_full", floor + max(.1, min(.25, 1.-floor)))
        amount = ((probability-floor) / (full-floor)).clip(0.,1.)
        return (support * amount * amount * (3.-2.*amount)).astype("f")

    def contact_probability(self, evidence, hidden):
        # The current 16 spectral bands add frication evidence to the fitted tongue representation.
        x = contact_evidence(evidence, hidden)
        logit = np.einsum("nf,f->n", x, self.weights["contact_w"], optimize=False) + self.weights["contact_b"]
        return 1. / (1. + np.exp(-logit.clip(-35.,35.)))

    def apply(self, windows, phon):
        return self.estimate(windows, phon)[0]


@lru_cache(maxsize=1)
def tongue_model():
    path = ROOT / "assets/mandarin-tongue.npz"
    return MandarinTongueMotion(path) if path.is_file() else None


@lru_cache(maxsize=1)
def anterior_arch_fit():
    config = ConfigParser(interpolation=None)
    config.read(ROOT / "ue5/ActorStudioUE/Config/DefaultGame.ini", encoding="utf-8-sig")
    path = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host/Face/SKM_MHC_EastAsian_Host_FaceMesh"
    section = "BioFrame.PortraitTongue " + path + ".SKM_MHC_EastAsian_Host_FaceMesh"
    if section not in config:
        return None
    keys = ("RestMm","JawOpenMm","JawForwardMm","JawLateralMm","TipUpMm","BladeUpMm","RetractMm","DropMm","JawDropMm","ReserveMm")
    values = {k:config[section].getfloat(k) for k in keys}
    if any(v is None or not np.isfinite(v) or v < 0 for v in values.values()) or min(values["TipUpMm"],values["BladeUpMm"]) <= 0:
        raise ValueError("Invalid portrait anterior tongue calibration")
    return values


def approach_alveolar_ridge(tongue, face, contact):
    """Retarget a predicted apical closure to this host's inner dental arch on the final audio clock."""
    strength = np.asarray(contact, dtype="f").reshape(-1)
    if len(tongue) != len(face) or len(strength) != len(tongue):
        raise ValueError("Tongue frames, face frames and apical targets must match")
    if not strength.any():
        return tongue
    fit = anterior_arch_fit()
    if fit is None:
        return tongue
    pose = tongue.copy()
    jaw, forward, left, right = (face[:, FACE.index(k)] for k in ("jawOpen","jawForward","jawLeft","jawRight"))
    tip, blade, back, drop = pose.T
    gap = (fit["RestMm"] + fit["JawOpenMm"]*jaw - fit["JawForwardMm"]*forward - fit["JawLateralMm"]*abs(left-right)
           - fit["TipUpMm"]*tip - fit["BladeUpMm"]*blade + fit["RetractMm"]*back
           + (fit["DropMm"]+fit["JawDropMm"]*jaw)*drop)
    travel = strength.clip(0.,1.) * (gap - fit["ReserveMm"]).clip(min=0.)
    # Use the distal tip first. The blade can help with remaining travel within its own range.
    ceiling = ((1.05-drop)/.72).clip(0.,1.)
    tip_lift = np.minimum(travel/fit["TipUpMm"], (ceiling-tip).clip(min=0.))
    tip += tip_lift
    remaining = (travel-fit["TipUpMm"]*tip_lift).clip(min=0.)
    blade += np.minimum(remaining/fit["BladeUpMm"], (np.minimum(ceiling,1.15-back)-blade).clip(min=0.))
    return pose
