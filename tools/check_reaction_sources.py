"""Audit speaker activity and facial residual labels against simple references."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from runtime.features import offline
from runtime.reaction_api import RECORDINGS, catalogue
from runtime.reaction_spec import Appraisal
from runtime.rig import ROOT
from training.mandarin_review import CACHE as MANDARIN_SOURCE, turns


def main():
    source = ROOT/".cache/reaction-prepared"
    manifest = json.loads((source/"manifest.json").read_bytes())
    raw = ROOT/".cache/reaction-data/wav"
    sums = {s:np.zeros(4,dtype=np.int64) for s in ("train","val","test","mandarin")}
    correlations = {s:[] for s in sums}
    labels = {s:np.zeros(2,dtype=np.int64) for s in ("train","val","test")}
    scene_baselines = {s: [] for s in labels}
    transcript_ticks = 0
    annotated_overlap = 0
    turn_confusion = np.zeros(4, dtype=np.int64)

    def add(group, flags, wave):
        a,b = flags
        sums[group] += [len(a),a.sum(),b.sum(),(a&b).sum()]
        n=min(map(len,wave))
        left,right = (s[:n:8].astype("float64") for s in wave)
        corr = float(np.corrcoef(left,right)[0,1])
        if np.isfinite(corr):correlations[group].append(corr)
    for row in manifest["records"]:
        with np.load(source/row["file"]) as data:
            flags = data["x0"][:,-9:-7].T.astype(bool)
            split = row["split"]
            role_scores = []
            for role in (0, 1):
                truth = data[f"gate{role}"][:, 2] > 0.5
                positive = int(truth.sum())
                labels[split] += [len(truth), positive]
                role_scores.append(2 * positive / (len(truth) + positive))
            scene_baselines[split].append(float(np.mean(role_scores)))
        wavs = [sf.read(raw/f"{row['day']}_{actor}_{row['scenario']}.wav",dtype="float32")[0]
                for actor in row["actors"]]
        add(row["split"],flags,wavs)
    for row in catalogue().values():
        wavs = [sf.read(RECORDINGS/t["file"],dtype="float32") for t in row["tracks"]]
        features = [offline(samples,rate) for samples,rate in wavs]
        state = Appraisal()
        values = [state.step(a,b)[-9:-7] for a,b in zip(*features)]
        stride = manifest["stride"]
        predicted = np.asarray(values)[::stride].T.astype(bool)
        add("mandarin", predicted, [w[0] for w in wavs])
        times = row["start_s"] + (np.arange(predicted.shape[1]) * stride + 1) / 30
        annotation = np.zeros_like(predicted)
        for role, track in enumerate(row["tracks"]):
            source = Path(track["source_file"]).with_suffix(".txt")
            for start, end, _ in turns(MANDARIN_SOURCE / "TXT" / source, speaker=row["actors"][role]):
                annotation[role] |= (times >= start) & (times < end)
        transcript_ticks += len(times)
        annotated_overlap += int((annotation[0] & annotation[1]).sum())
        turn_confusion += [(predicted & annotation).sum(), (predicted & ~annotation).sum(),
                           (~predicted & annotation).sum(), (~predicted & ~annotation).sum()]
    result = {}
    for group,(n,left,right,both) in sums.items():
        info = dict(proposal_ticks=int(n),partner_active=float(left/n),own_active=float(right/n),
                    both_active=float(both/n),median_zero_lag_audio_correlation=float(np.median(correlations[group])))
        if group in labels:
            total,positive = labels[group]
            info.update(micro_label_prevalence=float(positive/total),
                        pooled_always_active_micro_f1=float(2*positive/(total+positive)),
                        scene_mean_always_active_micro_f1=float(np.mean(scene_baselines[group])))
        result[group] = info
    true_pos, false_pos, false_neg, true_neg = map(int, turn_confusion)
    result["mandarin"]["publisher_utterance_spans"] = {
        "ticks": transcript_ticks,
        "both_inside_spans": annotated_overlap / transcript_ticks,
        "tracks_active_inside": true_pos,
        "tracks_active_outside": false_pos,
        "tracks_inactive_inside": false_neg,
        "tracks_inactive_outside": true_neg,
        "description": "Named speaker utterance boundaries, excluding standalone noise markers. Includes within-utterance pauses."
    }
    (ROOT/"evidence/reactions/source-quality.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
