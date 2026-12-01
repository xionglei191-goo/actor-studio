"""Fit Mandarin acoustic onset evidence to synchronized SAIT-EMA TextGrids.

From the studio root:
  python -m training.train_lingual_onsets prepare MEDIA_ROOT TextGrids.zip WORK train development
  python -m training.train_lingual_onsets fit WORK PREVIOUS_TONGUE_MODEL OUTPUT
  python -m training.train_lingual_onsets prepare MEDIA_ROOT TextGrids.zip WORK test novel
"""
import argparse
import copy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from runtime.features import FPS, offline
from runtime.lingual_onsets import FRAME_WIDTH, acoustic_frames
from runtime.phonetics import OFFSETS
from tools.measure_mandarin_ema import phone_intervals
from training.fit_tongue_dynamics import selections

CLASSES = ("silence", "n_initial", "l", "n_final", "m", "ng", "d_t", "z_c_s", "zh_ch_sh",
           "j_q_x", "b_p", "g_k_h", "f", "r", "glide", "front_vowel", "round_vowel",
           "low_vowel", "mid_vowel", "apical_vowel", "other")
CONSONANTS = {phone: i for i, phones in enumerate((
    (), (), ("l",), (), ("m",), ("ŋ",), ("t","tʰ"), ("ts","tsʰ","s"),
    ("ʈʂ","ʈʂʰ","ʂ","tʂ","tʂʰ"), ("tɕ","tɕʰ","ɕ"), ("p","pʰ"),
    ("k","kʰ","x","h"), ("f",), ("ʐ","ɻ"), ("j","w","ɥ"))) for phone in phones}
TONE = str.maketrans("", "", "˥˦˧˨˩")


def phone_class(phone, word_start):
    if phone == "n":
        return 1 if word_start else 3
    if phone in CONSONANTS:
        return CONSONANTS[phone]
    vowel = phone.translate(TONE)
    if vowel.startswith(("z̩","ʐ̩","ɿ","ʅ","ɹ̩")):
        return 19
    if vowel.startswith(("i","y","ɪ","ʏ")):
        return 15
    if vowel.startswith(("o","u","ʊ","ɔ")):
        return 16
    if vowel.startswith(("a","ɑ","æ")):
        return 17
    if vowel.startswith(("e","ɛ","ə","ɤ","ɚ")):
        return 18
    return 20


def labels(grid, count):
    """Fractional occupancy on the same acoustic frame intervals used by the studio."""
    starts = {round(a,3) for a, _, _ in phone_intervals(grid, "words")}
    target = np.zeros((count, len(CLASSES)), dtype="f")
    for a, b, phone in phone_intervals(grid):
        first, last = max(0, int(np.floor(a*FPS))), min(count, int(np.ceil(b*FPS)))
        ids = np.arange(first, last)
        overlap = np.minimum(ids+1., b*FPS) - np.maximum(ids, a*FPS)
        target[ids, phone_class(phone, round(a,3) in starts)] += overlap.clip(0.,1.)
    target[:,0] = (1. - target[:,1:].sum(axis=1)).clip(0.,1.)
    return target / np.maximum(target.sum(axis=1, keepdims=True), 1.e-6)


def audio_rows(pcm, rate, new_rate):
    divisor = int(np.gcd(rate, new_rate))
    signal = resample_poly(pcm, new_rate//divisor, rate//divisor)
    return acoustic_frames(offline(signal, new_rate))


def prepare(args):
    args.work.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.grids) as grids:
        for split in args.splits:
            rows = {key: [] for key in ("read", "observed", "target", "take", "speaker", "prompt")}
            for take, (speaker, pos) in enumerate(selections(args.root, split)):
                wav = pos.with_suffix(".wav")
                pcm, rate = sf.read(wav, dtype="float32")
                if pcm.ndim != 1:
                    raise ValueError(f"Expected a single speech track in {wav}")
                read = audio_rows(pcm, rate, 24000)
                observed = audio_rows(pcm, rate, 16000)
                count = min(len(read), len(observed))
                grid = grids.read(f"TextGrids/{speaker}/{pos.stem}.TextGrid").decode("utf-8-sig")
                for key, values in (("read", read[:count]), ("observed", observed[:count]),
                                    ("target", labels(grid, count)), ("take", np.full(count,take)),
                                    ("speaker", np.full(count,speaker)), ("prompt", np.full(count,int(pos.stem)))):
                    rows[key].append(values)
            arrays = {k: np.concatenate(v) for k,v in rows.items()}
            np.savez(args.work / (split+".npz"), **arrays)
            print(split, int(arrays["take"][-1])+1, len(arrays["take"]), flush=True)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame = nn.Linear(FRAME_WIDTH, 40)
        self.time = nn.Linear(len(OFFSETS)*40, 80)
        self.readout = nn.Linear(80, len(CLASSES))

    def forward(self, x):
        return self.readout(self.time(self.frame(x).relu().flatten(1)).relu())


class Examples:
    def __init__(self, path):
        with np.load(path) as data:
            self.signals = torch.from_numpy(np.stack([data["read"],data["observed"]]))
            self.labels = torch.from_numpy(data["target"])
            take = data["take"]
        starts, counts = np.unique(take, return_index=True, return_counts=True)[1:]
        self.first = torch.from_numpy(np.repeat(starts,counts))
        self.last = torch.from_numpy(np.repeat(starts+counts-1,counts))
        self.offsets = torch.as_tensor(OFFSETS).clone()

    def windows(self, ids, observed, tempo=1.):
        offsets = (self.offsets * tempo).round().long()
        offsets = torch.where(observed[:,None], offsets.clamp(max=0), offsets)
        times = (ids[:,None] + offsets).clamp(self.first[ids,None], self.last[ids,None])
        return self.signals[observed.long()[:,None], times]


def predict(net, examples, observed):
    batches = []
    with torch.no_grad():
        for ids in torch.arange(len(examples.labels)).split(768):
            windows = examples.windows(ids, torch.full((len(ids),), observed))
            batches.append(net(windows).softmax(dim=1)[:,1:3].sum(dim=1))
    return torch.cat(batches).numpy()


def selection_score(net, examples):
    truth = examples.labels[:,1:3].sum(axis=1).numpy() >= .45
    scores = [average_precision_score(truth, predict(net, examples, observed)) for observed in (False, True)]
    return float(np.mean(scores))


def fit(args):
    torch.manual_seed(30974)
    torch.set_num_threads(4)
    train, dev = (Examples(args.work/(k+".npz")) for k in ("train","development"))
    mean = train.signals.mean(dim=(0,1))
    scale = train.signals.std(dim=(0,1)).clamp(min=.09)
    for group in (train, dev):
        group.signals = ((group.signals-mean)/scale).clamp(-5.,5.)
    net = Network()
    opt = torch.optim.AdamW(net.parameters(), lr=.0012, weight_decay=.012)
    labels = train.labels
    frequency = labels.mean(dim=0).clamp(min=1.e-5)
    balance = (frequency.mean()/frequency).pow(.40).clamp(.3,4.)
    speech = torch.nonzero(labels[:,0] < .98).flatten()
    silence = torch.nonzero(labels[:,0] >= .98).flatten()
    pos = torch.nonzero(labels[:,1:3].sum(dim=1) > .15).flatten()
    best, best_state, best_epoch = -1., None, 0
    for epoch in range(1, 40):
        subset = torch.cat((speech, silence[torch.randperm(len(silence))[:len(speech)//3]], pos))
        batches = subset[torch.randperm(len(subset))].split(512)
        for ids in batches:
            observed = torch.rand(len(ids)) < .38
            tempo = torch.empty(len(ids),1).uniform_(.82,1.22)
            x = train.windows(ids, observed, tempo)
            # A smooth change in spectral tilt and recording level varies timbre without shifting labels.
            tilt = torch.randn(len(ids),1,1)*.11
            x[:,:,:32] += tilt*torch.linspace(-1.,1.,32)
            x[:,:,32:34] += torch.randn(len(ids),1,1)*.15
            logits = net(F.dropout(x, p=.07, training=True))
            loss = -(F.log_softmax(logits,1)*labels[ids]*balance).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = selection_score(net, dev)
        print(epoch, round(score,5), flush=True)
        if score > best:
            best,best_state,best_epoch = score,copy.deepcopy(net.state_dict()),epoch
        if epoch-best_epoch >= 6:
            break
    net.load_state_dict(best_state)
    with np.load(args.previous,allow_pickle=False) as prev:
        if prev["version"].item() not in (2,3,4):
            raise ValueError("The onset fit needs a measured four-channel tongue model with an apical readout")
        weights = {k:prev[k] for k in prev.files if not k.startswith(("clock_", "onset_", "lateral_"))}
        weights["version"] = 2
    weights.update(onset_mean=mean.numpy(), onset_scale=scale.numpy(), onset_classes=np.array(CLASSES))
    for key, layer in (("frame",net.frame),("time",net.time),("readout",net.readout)):
        weights["onset_"+key+"_w"] = layer.weight.detach().numpy().T.copy()
        weights["onset_"+key+"_b"] = layer.bias.detach().numpy().copy()
    np.savez_compressed(args.output, **weights)
    print("selected epoch", best_epoch, "development mean average precision", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action",required=True)
    prep = cmds.add_parser("prepare")
    for k in ("root","grids","work"):
        prep.add_argument(k,type=Path)
    prep.add_argument("splits",nargs="+",choices=("train","development","test","novel"))
    train = cmds.add_parser("fit")
    for k in ("work","previous","output"):
        train.add_argument(k,type=Path)
    args = parser.parse_args()
    (prepare if args.action=="prepare" else fit)(args)
