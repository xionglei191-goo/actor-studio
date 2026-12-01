"""Measure the 60 Hz listener residual at the playback mixer against held-out facial motion."""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
import soundfile as sf
import torch

from runtime.features import offline
from runtime.reaction_control import ReactionController, TimedReactionController, load_decoder
from runtime.reaction_timing import load_timing
from training.train_listener_timing import CACHE, EVIDENCE, PREPARED, read_tracks
from training.train_reactions import write_json


FLOORS = (.0025, .005, .01)
MODES = ("small", "small-timing", "small-duplex")
SEED = 23


def measure(track, trace, floor):
    # Keep the same 25% prominence boundary convention as the reference at twice the sample rate.
    peak, props = find_peaks(trace, prominence=floor, width=(None, None), rel_height=.75, wlen=91)
    pulses = np.column_stack((np.floor(props["left_ips"]), peak, np.ceil(props["right_ips"])+1))
    valid = getattr(track, "valid", None)
    if valid is not None:
        pulses = pulses[valid[(pulses[:,0].astype(int)//2).clip(0,len(valid)-1)]]
    truth = 2 * track.events[:, :3].astype(int)
    distance = np.abs(truth[:, None, 0] - pulses[None, :, 0])
    a, b = linear_sum_assignment(np.where(distance <= 12, distance, 100000))
    ok = distance[a, b] <= 12
    a, b = a[ok], b[ok]
    quiet = track.quiet & ~track.flags[:, 1]
    missed_match = np.ones(len(pulses), bool)
    missed_match[b] = False
    at = (pulses[missed_match, 0].astype(int) // 2).clip(0, len(quiet)-1)
    total_error = np.abs(truth[a]-pulses[b]).sum(axis=0)
    return np.r_[len(truth), len(pulses), len(b), quiet[at].sum(), quiet.sum(), total_error]


def summarize(total):
    refs, pulses, hits, false_quiet, quiet_frames = map(int, total[:5])
    return dict(reference_events=refs, output_pulses=pulses, matches=hits,
                precision=hits/max(1, pulses), recall=hits/max(1, refs),
                f1=2*hits/max(1, refs+pulses), quiet_false_per_min=false_quiet*1800/max(1, quiet_frames),
                mean_abs_error_ms=dict(zip(("onset", "peak", "offset"),
                                           (total[5:]*1000/(60*hits)).tolist())) if hits else None)


def evaluate():
    torch.set_num_threads(2)
    model = load_decoder("small")
    config = load_timing()
    tracks = {(t.name, t.role):t for t in read_tracks()["test"]}
    manifest = json.loads((PREPARED/"manifest.json").read_bytes())
    sums = {floor:{mode:np.zeros(8) for mode in MODES} for floor in FLOORS}
    for row in manifest["records"]:
        if row["split"] != "test":
            continue
        audio = [offline(*sf.read(CACHE/"wav"/f"{row['day']}_{actor}_{row['scenario']}.wav", dtype="float32"))
                 for actor in row["actors"]]
        with np.load(PREPARED/row["file"], allow_pickle=False) as inputs:
            cues = [{w["frame"]:w["affect"] for w in json.loads(str(inputs[f"words{i}"]))} for i in (0,1)]
        for role in (0,1):
            track = tracks[row["id"], role]
            other = 1-role
            for mode in MODES:
                if mode == "small":
                    control = ReactionController(model, seed=SEED)
                else:
                    policy = "original-onset" if mode == "small-timing" else "duplex"
                    control = TimedReactionController(model, dict(config, policy=policy), seed=SEED)
                trace = np.zeros(len(track.flags)*2)
                for k in range(len(trace)):
                    i = k//2-1
                    if i >= 0 and k % 2 == 0:
                        control.observe(audio[other][i], audio[role][i], cues[other].get(i), cues[role].get(i),
                                        voice=track.flags[i] if mode != "small" else None)
                    _, _, micro = control.sample(k)
                    if not control.voices[1]:
                        trace[k] = np.max(np.abs(micro))
                for floor in FLOORS:
                    sums[floor][mode] += measure(track, trace, floor)
        print(row["id"], flush=True)
    write_json(EVIDENCE/"listener-output.json", dict(source="InterAct", split="test", seed=SEED, scenes=12,
               rate=60, reference_rate=30, tolerance_ms=200,
               measurement="Absolute maximum listener residual after speaking mask, before addition and clipping to the face",
               unit="fraction of full actuator travel; thresholds are signal measures, not human visibility thresholds",
               thresholds={str(f):{m:summarize(v) for m,v in scores.items()} for f,scores in sums.items()}))


if __name__ == "__main__":
    evaluate()
