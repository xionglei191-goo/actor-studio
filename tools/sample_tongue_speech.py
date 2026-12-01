"""Export matched free and retargeted UE poses from the default speaking path and real SAIT-EMA speech."""
import argparse
from collections import defaultdict, deque
from contextlib import ExitStack
import json
from pathlib import Path
import re
from threading import Event
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from runtime import serve
from runtime.articulation import NativeFaceAnchor
from runtime.bioframe_stream import BioFrameBroadcaster
from runtime.mandarin_tongue import MandarinTongueMotion, tongue_model
from tools.measure_mandarin_ema import phone_intervals


class RecordedVoice:
    def __init__(self, wav):
        samples, rate = sf.read(wav, dtype="float32")
        if samples.ndim != 1:
            raise ValueError(f"Expected monaural source speech in {wav}")
        divisor = int(np.gcd(24000, rate))
        self.samples = resample_poly(samples, 24000//divisor, rate//divisor)

    def stream(self, *args, **kwargs):
        for start in range(0, len(self.samples), 2400):
            yield self.samples[start:start+2400], 24000


def previous_tongue_clock(path):
    """Recover the previous timing rule using the identical four-channel weights in the released model."""
    model = MandarinTongueMotion(path)
    if model.version < 2:
        raise ValueError("This comparison requires the measured four-channel model with an apical readout")
    model.version = 2
    return model


def render(wav, text, *, candidate=None, previous=None, lateral_trace=None, height_trace=None):
    rows = []
    retarget = serve.approach_alveolar_ridge
    queued = deque()
    reference_anchor = NativeFaceAnchor()
    broadcaster = BioFrameBroadcaster(udp_enabled=False)

    def capture(tongue, face, target):
        final = retarget(tongue, face, target)
        reference = (retarget(tongue, face, reference_anchor.apical(queued.popleft()))
                     if previous is not None else tongue)
        rows.append(np.column_stack((face, reference, final)))
        return final

    def check(packet):
        if packet["type"] == "error":
            raise RuntimeError(str(packet))

    # The isolated process substitutes only the speech source and observes the production retarget.
    with ExitStack() as stack:
        stack.enter_context(patch.object(serve, "voice", RecordedVoice(wav)))
        stack.enter_context(patch.object(serve, "approach_alveolar_ridge", capture))
        if lateral_trace is not None or height_trace is not None:
            push = broadcaster.push_speech_chunk
            def capture_organs(*args, **kwargs):
                if lateral_trace is not None:
                    lateral_trace.append(np.asarray(kwargs["tongue_lateral_aperture"]).copy())
                if height_trace is not None:
                    if kwargs.get("tongue_tip_height_mm") is None:
                        raise ValueError("This checkpoint has no signed tongue-height estimate")
                    height_trace.append(np.asarray(kwargs["tongue_tip_height_mm"]).copy())
                return push(*args, **kwargs)
            stack.enter_context(patch.object(broadcaster,"push_speech_chunk",capture_organs))
        if candidate is not None or previous is not None:
            current = candidate if candidate is not None else tongue_model()
            stack.enter_context(patch("runtime.articulation.tongue_model",return_value=current))
        if previous is not None:
            estimate = current.estimate
            def both(windows, phon):
                pose, amount = estimate(windows,phon)
                old_pose, old_amount = previous.estimate(windows,phon)
                if not np.allclose(pose, old_pose, atol=1.e-7, rtol=0.):
                    raise ValueError("A timing comparison requires identical unconstrained tongue trajectories")
                queued.append(old_amount)
                return pose, amount
            stack.enter_context(patch.object(current,"estimate",both))
        serve.perform(dict(text=text, history="", seed=23, model="V10-DualPath-60Hz"), Event(), check,
                      broadcaster)
    if queued:
        raise ValueError("Unmatched speech timing observations")
    return np.concatenate(rows)


def measure_sensors(results, speaker, wav, grid, onsets, values, units):
    """Compare the wire poses with the measured tongue at the matching 30 Hz audio bins."""
    from training.train_mandarin_tongue import aligned_recording, target
    aligned = aligned_recording(wav.with_suffix(".pos"),speaker,grid)
    if aligned is None:
        return
    _, frames, xyz = aligned
    count = len(values)//2
    inside = frames < count
    truth = target({"target":xyz[inside]}, units)
    frames = frames[inside]
    times = (frames+.5)/30
    paired = values[:2*count,-8:].reshape(count,2,2,4).mean(axis=1)[frames]
    residual = paired-truth[:,None,:]
    contiguous = frames[3:] - frames[:-3] == 3
    masks = {"all":np.ones(len(times),bool)}
    for group, phones in (("n",("n",)), ("l",("l",)), ("s-sh",("s","ʂ"))):
        mask = np.zeros(len(times),bool)
        for start,end,phone in onsets:
            if phone in phones:
                mask |= (times>=start) & (times<=end)
        masks[group] = mask
    for group, mask in masks.items():
        if mask.any():
            results[group][speaker].append((np.abs(residual[mask]),
                np.abs(residual[3:] - residual[:-3])[contiguous & mask[3:]]))


def sensor_summary(results):
    report = {}
    for group, people in results.items():
        by_person = [tuple(np.concatenate(parts) for parts in zip(*takes)) for takes in people.values()]
        report[group] = {"speakers":len(people), "frames":sum(len(err) for err,_ in by_person)}
        for k,name in enumerate(("mae","change_mae_100ms")):
            usable = [items[k].mean(axis=0) for items in by_person if len(items[k])]
            report[group][name] = np.mean(usable,axis=0).tolist() if usable else None
    return report


def sample(args):
    texts = dict(re.findall(r"^(\d+)\s+(\S+)", args.materials.read_text("utf-8-sig"), re.M))
    poses = {}
    candidate = MandarinTongueMotion(args.model) if args.model else None
    previous = MandarinTongueMotion(args.baseline_model) if args.baseline_model else None
    fitted = args.model or serve.ROOT/"assets/mandarin-tongue.npz"
    if args.compare_previous_clock:
        previous = previous_tongue_clock(fitted)
    sensor_results = defaultdict(lambda:defaultdict(list))
    if args.sensor_report:
        with np.load(fitted,allow_pickle=False) as weights:
            units = weights["units_mm"]
    with ZipFile(args.grids) as grids:
        for speaker in args.speakers:
            for prompt in args.prompts:
                wav = args.media / speaker / (prompt+".wav")
                grid = grids.read(f"TextGrids/{speaker}/{prompt}.TextGrid").decode("utf-8-sig")
                starts = {round(a, 3) for a, _, _ in phone_intervals(grid, "words")}
                onsets = [(a,b,p) for a,b,p in phone_intervals(grid) if round(a, 3) in starts]
                side = [] if args.compare_side or args.compare_height else None
                height = [] if args.compare_height else None
                values = render(wav, texts[prompt], candidate=candidate, previous=previous, lateral_trace=side, height_trace=height)
                if height is not None:
                    height = np.concatenate(height)
                    if len(height) != len(values):
                        raise ValueError("Tongue height and face frames are not synchronized")
                if side is not None:
                    side = np.concatenate(side)
                    if len(side) != len(values):
                        raise ValueError("Tongue-side and centerline frames are not synchronized")
                if args.sensor_report:
                    measure_sensors(sensor_results,speaker,wav,grid,onsets,values,units)
                if args.compare_height:
                    intervals = [(a,b) for a,b,phone in phone_intervals(grid) if phone.strip() and phone not in ("sp","sil")]
                    if not intervals:
                        continue
                    starts = np.rint(np.linspace(intervals[0][0]+.10, intervals[-1][1]-.15, 6)*60).astype(int)
                    for pair, start in enumerate(starts):
                        for offset in (0,6):
                            frame = start+offset
                            if frame < 0 or frame >= len(values):
                                continue
                            row = values[frame]
                            base = dict(face=row[:-8].tolist(), tongue=row[-4:].tolist(), lateral=float(side[frame]), frame=int(frame))
                            name = f"{speaker}_{prompt}_t{pair}_{offset}"
                            poses[name+"_base"] = base
                            poses[name+"_final"] = {**base, "tongue_tip_height_mm":float(height[frame])}
                    continue
                for family, phones in (("apical", ("n","l")), ("fricative", ("s","ʂ"))):
                    matches = [(a,b,p) for a,b,p in onsets if p in phones]
                    if not matches:
                        continue
                    chosen = matches if args.all_matches else [max(matches, key=lambda item: item[1]-item[0])]
                    for j, (a,b,phone) in enumerate(chosen):
                        label = f"{family}{j+1}" if args.all_matches else family
                        for fraction in args.phases:
                            frame = int((a+fraction*(b-a))*60)
                            row = values[frame]
                            baseline = "previous" if previous is not None else "free"
                            comparisons = (("base", row[-4:], 0.), ("final", row[-4:], float(side[frame]))) if side is not None else (
                                (baseline,row[-8:-4],0.), ("final",row[-4:],0.))
                            for mode, four, aperture in comparisons:
                                name = f"{speaker}_{prompt}_{label}_{fraction:g}_{mode}"
                                poses[name] = dict(face=row[:-8].tolist(), tongue=four.tolist(), phone=phone, frame=frame)
                                if side is not None:
                                    poses[name]["lateral"] = aperture
    if not poses:
        raise ValueError("No matching annotated initials in the input recordings")
    args.output.write_text(json.dumps(poses), encoding="utf8")
    if args.sensor_report:
        args.sensor_report.write_text(json.dumps(sensor_summary(sensor_results),indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("media","grids","materials","output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--speakers", nargs="+", default=["F005","M005","A_F001","A_M001"])
    parser.add_argument("--prompts", nargs="+", required=True)
    parser.add_argument("--phases", type=float, nargs="+", default=[.5])
    parser.add_argument("--model",type=Path)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--baseline-model",type=Path, help="compare timing fits on the same UE face and unconstrained tongue")
    comparison.add_argument("--compare-previous-clock",action="store_true",help="reproduce the previous timing from the retained model")
    comparison.add_argument("--compare-side",action="store_true",help="toggle tongue-side shaping on identical final face and four-channel tongue poses")
    comparison.add_argument("--compare-height", action="store_true", help="export matched 100 ms pairs with and without signed height on the same jaw, tongue and audio clock")
    parser.add_argument("--all-matches",action="store_true")
    parser.add_argument("--sensor-report",type=Path,help="compare both wire poses with synchronized .pos recordings")
    options = parser.parse_args()
    if any(not 0 <= phase <= 1 for phase in options.phases):
        parser.error("phases must lie in [0, 1]")
    sample(options)
