"""Compare actor-average and time-aligned real sadness supervision on identical audio windows."""

from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn import functional as F

import round2_contrast as prior
import trainer as t


GROUPS = ("browInnerUp", "browOuterUp", "browDown", "eyeSquint", "mouthFrown", "mouthSmile")
COLUMNS = [[i for i,ch in enumerate(t.CHANNELS) if t.FACE[ch].startswith(name)] for name in GROUPS]
if list(map(len, COLUMNS)) != [1, 2, 2, 2, 2, 2]:
    raise ValueError("Unexpected brow, eyelid or mouth-corner channels")
LAG = 4


def group_values(face):
    return np.stack([face[..., indices].mean(-1) for indices in COLUMNS], axis=-1)


class SadExamples:
    def __init__(self, rows):
        actor_neutral, scene_neutral = defaultdict(list), defaultdict(list)
        sad = []
        for row in rows:
            if row["visual_label"] not in ("sadness", "neutral"):
                continue
            _, face, valid = t.track(row["id"])
            keep = valid[np.linspace(0, len(valid)-1, 48, dtype=int)]
            cues = group_values(face[keep])
            if row["visual_label"] == "neutral":
                actor_neutral[row["speaker"]].append(cues.mean(0))
                scene_neutral[row["speaker"], row["group"]].append(cues.mean(0))
            else:
                is_valid = np.zeros(len(face), dtype=bool)
                is_valid[valid] = True
                # Both endpoints and the intervening 30 Hz ticks must all be voiced and valid.
                ends = valid[np.logical_and.reduce([is_valid[valid-d] for d in range(LAG+1)])]
                sad.append((row, cues, ends))
        self.examples, actor_deltas, levels = {}, defaultdict(list), []
        for row, cues, ends in sad:
            actor, group = row["speaker"], row["group"]
            if actor not in actor_neutral or not len(ends):
                continue
            matched = scene_neutral.get((actor,group))
            baseline = np.mean(matched or actor_neutral[actor], axis=0).astype(np.float32)
            delta = cues - baseline
            actor_deltas[actor].append(delta.mean(0))
            levels.append(delta)
            self.examples[row["id"]] = (actor, baseline, ends, bool(matched))
        if not self.examples:
            raise ValueError("No same-actor sadness/neutral voiced pairs")
        self.static = {actor:np.mean(values, axis=0) for actor,values in actor_deltas.items()}
        self.scale = np.clip(np.quantile(np.abs(np.concatenate(levels)), .75, axis=0), .025, .25).astype(np.float32)
        self.support = dict(sad_sources=len(sad), eligible=len(self.examples), actors=len(self.static),
                            scene_matched=sum(v[3] for v in self.examples.values()),
                            actor_fallback=sum(not v[3] for v in self.examples.values()),
                            available_frame_pairs=sum(len(v[2]) for v in self.examples.values()),
                            scales=self.scale.tolist(), groups=GROUPS)

    def pairs(self, uid, mode, seed=None, epoch=None):
        actor, baseline, ends, _ = self.examples[uid]
        sound, face, _ = t.track(uid)
        if seed is None:
            count = min(9, len(ends))
            chosen = ends[np.linspace(0, len(ends)-1, count, dtype=int)]
        else:
            rng = np.random.default_rng(t.stable_key(f"r6-sad/{seed}/{epoch}/{uid}"))
            chosen = rng.choice(ends, size=1)
        indices = np.stack([chosen-LAG, chosen], axis=1)
        windows = sound[indices[..., None] + np.arange(-32,1)]
        truth = group_values(face[indices]) - baseline
        if mode == "mean":
            truth = np.broadcast_to(self.static[actor], truth.shape).copy()
        elif mode != "trace":
            raise ValueError("Unknown sixth-round target")
        return windows, truth


def predicted_delta(net, projector, windows, device):
    count = len(windows)
    audio = torch.as_tensor(windows, device=device).flatten(0, 1)
    both = torch.cat([audio, audio])
    vectors = torch.as_tensor(np.stack([t.VECTORS["sadness"],t.VECTORS["neutral"]]), device=device)
    affect = vectors.repeat_interleave(len(audio), dim=0)
    output = t.decompose(net, both, affect, False)
    face = projector(output["m_total"], output["tmj"])
    cues = torch.stack([face[:,c].mean(1) for c in COLUMNS], dim=1).reshape(2,count,2,len(GROUPS))
    return cues[0] - cues[1]


def objective(mode, actor_targets, sad_examples, device):
    scale = torch.as_tensor(sad_examples.scale, device=device)
    neutral_vector = torch.as_tensor(t.VECTORS["neutral"], device=device)
    zero = np.zeros(len(t.CHANNELS), dtype=np.float32)

    def update(net, teacher, projector, opt, records, weights, scales, seed, epoch, device, mixed):
        if mixed:
            raise ValueError("The matched comparison uses FP32")
        count = t.CONFIG["windows_per_clip"]
        audio, truth, affect = t.windows(records, count, device, seed, epoch)
        keys = [(r["speaker"],r["visual_label"]) for r in records]
        target = torch.as_tensor(np.stack([actor_targets.get(k,zero) for k in keys]),device=device).repeat_interleave(count,0)
        use = torch.tensor([k in actor_targets for k in keys],device=device).repeat_interleave(count)
        weight = torch.tensor([weights[k[1]] for k in keys],device=device).repeat_interleave(count)
        denom = weight.sum()
        opt.zero_grad(set_to_none=True)
        total = 0.
        for start in range(0,len(audio),32):
            s = slice(start,start+32)
            with torch.no_grad():
                base = t.decompose(teacher, audio[s], affect[s], False)
            out = t.decompose(net, audio[s], affect[s], False)
            pred = projector(out["m_total"],out["tmj"])
            face = F.smooth_l1_loss(pred,truth[s],beta=.06,reduction="none").mean(1)
            drift = (out["m_vol"][...,t.fit.MUSCLES]-base["m_vol"][...,t.fit.MUSCLES]).square().mean((1,2))
            protect = ((t.protected(out)-t.protected(base))/scales).square().mean((1,2))
            loss = ((face+t.CONFIG["drift"]*drift+t.CONFIG["protected"]*protect)*weight[s]).sum()
            eligible = use[s]
            if eligible.any():
                same = audio[s][eligible]
                other = t.decompose(net,same,neutral_vector.expand(len(same),-1),False)
                delta = pred[eligible]-projector(other["m_total"],other["tmj"])
                error = F.smooth_l1_loss(delta,target[s][eligible],beta=.06,reduction="none").mean(1)
                loss += prior.LAMBDA*(error*weight[s][eligible]).sum()
            loss = loss/denom
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite real-track loss")
            loss.backward()
            total += loss.item()
        pairs = [sad_examples.pairs(r["id"],mode,seed,epoch) for r in records if r["id"] in sad_examples.examples]
        if pairs:
            x, y = (np.concatenate(v) for v in zip(*pairs))
            estimate = predicted_delta(net,projector,x,device) / scale
            y = torch.as_tensor(y,device=device) / scale
            level = F.smooth_l1_loss(estimate,y,beta=.5)
            motion = F.smooth_l1_loss(estimate[:,1]-estimate[:,0],y[:,1]-y[:,0],beta=.5)
            extra = .025*level + .010*motion
            if not torch.isfinite(extra):
                raise ValueError("Nonfinite sadness trajectory loss")
            extra.backward()
            total += extra.item()
        if any(p.grad is None for p in net.parameters() if p.requires_grad):
            raise ValueError("Missing full-parameter gradient")
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .6, error_if_nonfinite=True)
        opt.step()
        return total, float(norm)
    return update


@torch.no_grad()
def evaluate_sadness(net, projector, examples, train_scale, device):
    actors = defaultdict(list)
    totals = Counter()
    per_clip = []
    for uid, (actor, _, _, matched) in examples.examples.items():
        x, truth = examples.pairs(uid,"trace")
        pred = predicted_delta(net,projector,x,device).cpu().numpy()
        # Both arms are always compared with real aligned targets on the held-out actors.
        change = np.diff(truth,axis=1)[:,0]
        predicted_change = np.diff(pred,axis=1)[:,0]
        values = np.array([np.abs((pred-truth)/train_scale).mean(),
                           np.abs((predicted_change-change)/train_scale).mean(),
                           np.abs(change/train_scale).mean()])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite development metric")
        actors[actor].append(values)
        totals["pairs"] += len(x)
        totals["scene_matched"] += int(matched)
        per_clip.append(dict(id=uid, speaker=actor, pairs=len(x), target=truth.mean((0,1)).tolist(),
                             predicted=pred.mean((0,1)).tolist(), errors=values.tolist()))
    by_actor = {a:np.mean(vals,axis=0).tolist() for a,vals in actors.items()}
    level, motion, stationary = np.mean(list(by_actor.values()),axis=0)
    return dict(clips=len(per_clip), actors=by_actor, pairs=totals["pairs"], scene_matched=totals["scene_matched"],
                level_mae=float(level), motion_mae=float(motion), fixed_motion_mae=float(stationary), cases=per_clip)
