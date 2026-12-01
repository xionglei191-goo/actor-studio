"""Supervise same-utterance emotion changes through a measured or identity response."""

import numpy as np
import torch
from torch.nn import functional as F

import round2_contrast as prior
import trainer as t


LABELS = ("neutral", "anger", "sadness")
GROUPS = ("browDown", "eyeSquint", "browInnerUp", "mouthFrown")
COLUMNS = [[i for i, chan in enumerate(t.CHANNELS) if t.FACE[chan].startswith(name)] for name in GROUPS]
if list(map(len, COLUMNS)) != [2, 2, 1, 2]:
    raise ValueError("Facial groups differ from the frozen native driver")


def cues(net, projector, audio, affect):
    out = t.decompose(net, audio, affect, False)
    pred = projector(out["m_total"], out["tmj"])
    return torch.stack([pred[:, cols].mean(1) for cols in COLUMNS], dim=1)


def objective(arm, targets, response, device):
    if list(LABELS) != response["labels"] or list(GROUPS) != response["groups"] or arm not in ("camera", "identity"):
        raise ValueError("Response axes or arm changed")
    measured = torch.tensor(response["matrix"], device=device, dtype=torch.float32)
    if measured.shape != (3, 4, 4) or not measured.isfinite().all():
        raise ValueError("Invalid response matrix")
    matrix = measured if arm == "camera" else torch.eye(4, device=device).expand_as(measured)
    vectors = torch.tensor(np.stack([t.VECTORS[k] for k in LABELS]), device=device)
    target_change = torch.tensor([.010, .030, .040, .015], device=device)
    zero = np.zeros(len(t.CHANNELS), dtype=np.float32)

    def update(net, teacher, projector, opt, records, weights, scales, seed, epoch, device, mixed):
        if mixed:
            raise ValueError("Fifth round requires FP32")
        count = t.CONFIG["windows_per_clip"]
        audio, truth, affect = t.windows(records, count, device, seed, epoch)
        keys = [(r["speaker"], r["visual_label"]) for r in records]
        goal = torch.from_numpy(np.stack([targets.get(k, zero) for k in keys])).to(device).repeat_interleave(count, 0)
        use = torch.tensor([k in targets for k in keys], device=device).repeat_interleave(count)
        sample_weights = torch.tensor([weights[k[1]] for k in keys], device=device).repeat_interleave(count)
        denom = sample_weights.sum()
        opt.zero_grad(set_to_none=True)
        total = 0.
        for first in range(0, len(audio), 32):
            s = slice(first, first + 32)
            with torch.no_grad():
                base = t.decompose(teacher, audio[s], affect[s], False)
            out = t.decompose(net, audio[s], affect[s], False)
            pred = projector(out["m_total"], out["tmj"])
            face = F.smooth_l1_loss(pred, truth[s], beta=.06, reduction="none").mean(1)
            drift = (out["m_vol"][..., t.fit.MUSCLES] - base["m_vol"][..., t.fit.MUSCLES]).square().mean((1, 2))
            protected = ((t.protected(out) - t.protected(base)) / scales).square().mean((1, 2))
            w = sample_weights[s]
            loss = ((face + t.CONFIG["drift"] * drift + t.CONFIG["protected"] * protected) * w).sum()
            eligible = use[s]
            if eligible.any():
                same = audio[s][eligible]
                neutral = t.decompose(net, same, vectors[0].expand(len(same), -1), False)
                diff = pred[eligible] - projector(neutral["m_total"], neutral["tmj"])
                contrast = F.smooth_l1_loss(diff, goal[s][eligible], beta=.06, reduction="none").mean(1)
                loss = loss + prior.LAMBDA * (contrast * w[eligible]).sum()
            loss = loss / denom
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite reference loss")
            loss.backward()
            total += loss.item()
        same = audio[::count].repeat_interleave(3, 0)
        conditions = vectors.repeat(len(records), 1)
        with torch.no_grad():
            reference = cues(teacher, projector, same, conditions)
        raw = (cues(net, projector, same, conditions) - reference).reshape(len(records), 3, 4)
        delta = torch.einsum("eoi,nei->neo", matrix, raw)
        relative = torch.cat((delta[:, 1, :2] - delta[:, 0, :2], delta[:, 2, 2:] - delta[:, 0, 2:]), dim=1)
        aux = .35 * F.smooth_l1_loss(delta[:, 0], torch.zeros_like(delta[:, 0]), beta=.025)
        aux = aux + .50 * F.smooth_l1_loss(relative, target_change.expand_as(relative), beta=.025)
        if not torch.isfinite(aux):
            raise ValueError("Nonfinite driver cost")
        aux.backward()
        if any(p.grad is None for p in net.parameters() if p.requires_grad):
            raise ValueError("Missing full-parameter gradient")
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .6, error_if_nonfinite=True)
        opt.step()
        return total + aux.item(), float(norm)
    return update
