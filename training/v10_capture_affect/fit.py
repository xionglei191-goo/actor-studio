"""Fine-tune selected rows of the original V10 voluntary face head on labelled captured speech."""

import argparse
from collections import defaultdict
import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from physics.muscle_atlas import MUSCLE_COUNT, MUSCLE_INDEX
from physics.neural_soft_tissue import NeuralSoftTissueField
from physics.spontaneous_micro import SPEECH_CORE_INDICES
from runtime import expression_projection as calibration
from runtime.rig import FACE, ROOT
from runtime.speaking_intent import primary_choices
from runtime.v9_performance import V10PerformanceEngine, _muscles_to_anatomical_arkit51
from training.train_v10_dual_pathway import DualPathwayNeuromuscularV10
from training.v10_capture_affect.data import CACHE, LABELS, REGIONS, REPORT, digest, read, write


MODELS = ROOT / "assets/v9/models"
BASE = MODELS / "v10-dualpath-60hz.pt"
CANDIDATE = REPORT / "candidate"
CHOSEN = (
    "frontalis_medial",
    "frontalis_lateral",
    "corrugator_supercilii",
    "procerus",
    "orbicularis_oculi_orbital",
    "orbicularis_oculi_palpebral",
    "nasalis",
    "levator_labii_sup_alaeque_nasi",
    "zygomaticus_major",
    "zygomaticus_minor",
    "levator_anguli_oris",
    "depressor_anguli_oris",
    "risorius",
)
MUSCLES = sorted(
    index for name, index in MUSCLE_INDEX.items() if name.removesuffix("_L").removesuffix("_R") in CHOSEN
)
assert set(MUSCLES).isdisjoint(SPEECH_CORE_INDICES)


def vectors():
    return {k: np.array(v["affect"], dtype="f4") for k, v in primary_choices().items()}


def load_model(ck):
    net = DualPathwayNeuromuscularV10(
        d_model=ck["config"]["d_model"],
        n_layers=ck["config"]["n_layers"],
        n_heads=6,
        use_affect_vol_gate=bool(ck["config"].get("use_affect_vol_gate", False)),
    )
    net.load_state_dict(ck["state_dict"], strict=True)
    return net.eval()


class FaceProjector(nn.Module):
    """Differentiable version of the deployed projection for the observed expression channels."""

    def __init__(self, engine, channels):
        super().__init__()
        state = torch.load(MODELS / "v9-soft-tissue-field.pt", map_location="cpu", weights_only=True)
        self.field = NeuralSoftTissueField(**state["config"])
        self.field.load_state_dict(state["state_dict"])
        self.field.requires_grad_(False).eval()
        self.channels = list(channels)
        self.register_buffer("physical", torch.from_numpy(engine._P_arkit.T.copy()))
        self.register_buffer("free", torch.from_numpy(engine._free))
        self.register_buffer("gram_t", torch.from_numpy(engine._gram[engine._free].T.copy()))
        self.register_buffer("cross_t", torch.from_numpy(engine._cross[engine._free].T.copy()))
        self.step = float(engine._step)
        self.register_buffer("rest", torch.from_numpy(engine._c_disp0.copy()))
        # The expression columns of the anatomical transfer are piecewise linear in muscle weights.
        slopes = (
            _muscles_to_anatomical_arkit51(
                0.05 * np.eye(MUSCLE_COUNT, dtype="f4"), np.zeros((MUSCLE_COUNT, 3), "f4")
            )
            / 0.05
        )
        self.register_buffer("anatomical", torch.from_numpy(slopes))
        self.register_buffer("correction", torch.from_numpy(calibration._WEIGHTS))
        self.register_buffer("pairs", torch.from_numpy(calibration.EXPRESSION_CHANNELS))
        self.register_buffer("features", torch.from_numpy(calibration._MUSCLE_COLUMNS))

    def forward(self, muscles, jaw):
        # Three adjacent 60 Hz frames supply the velocities and both samples of one 30 Hz frame.
        m, q = muscles[:, 1:], jaw[:, 1:]
        state = torch.cat([m, q, muscles.diff(dim=1) * 60, jaw.diff(dim=1) * 60], dim=-1)
        disp, _ = self.field(state.reshape(-1, state.shape[-1]))
        delta = disp - self.rest
        physical = (delta @ self.physical).clamp(0, 1)
        rhs = delta @ self.cross_t
        for _ in range(3):
            change = (physical @ self.gram_t - rhs) * self.step
            physical = physical.index_copy(1, self.free, (physical[:, self.free]-change).clamp(0, 1))
        physical = physical.reshape(len(m), 2, -1)
        face = 0.45 * physical + 0.55 * (m @ self.anatomical).clamp(0, 1)
        initial = face[..., self.pairs]
        features = torch.cat([initial, m[..., self.features]], dim=-1)
        result = face.clone()
        result[..., self.pairs] = (initial + features @ self.correction).clamp(0, 1)
        return result[..., self.channels].mean(dim=1)


def precompute(model, rows, device, channels, samples=48, *, cache=CACHE):
    buffer = defaultdict(list)
    hidden = []
    hook = model.head_vol_muscles.register_forward_pre_hook(
        lambda layer, args: hidden.append(args[0][:, -3:].detach())
    )
    vecs = vectors()
    try:
        with torch.inference_mode():
            for rec, r in enumerate(rows):
                with np.load(cache / "prepared" / r["file"], allow_pickle=False) as z:
                    audio = z["audio"]
                    voiced = np.where(z["speech"] & (np.arange(len(audio)) >= 32))[0]
                    ids = voiced[np.linspace(0, len(voiced) - 1, samples, dtype=int)]
                    truth = z["face"][ids][:, channels]
                # 32 previous frames match the live V10 ring; no future audio or facial input.
                windows = torch.from_numpy(audio[ids[:, None] + np.arange(-32, 1)]).to(device)
                for batch in windows.split(8):
                    aff = torch.from_numpy(vecs[r["label"]]).to(device).expand(len(batch), -1)
                    out = model.forward_decomposed(batch, aff)
                    buffer["h"].append(hidden.pop().cpu())
                    for key, field in (("vol", "m_vol"), ("lim", "m_lim"), ("jaw", "tmj")):
                        buffer[key].append(out[field][:, -3:].cpu())
                buffer["truth"].append(torch.from_numpy(truth))
                buffer["record"].append(torch.full((len(ids),), rec))
    finally:
        hook.remove()
    return {k: torch.cat(v).to(device) for k, v in buffer.items()}


class Pilot(nn.Module):
    def __init__(self, projector, dimensions):
        super().__init__()
        self.projector = projector
        self.register_buffer("indices", torch.as_tensor(MUSCLES, dtype=torch.long))
        self.dw = nn.Parameter(torch.zeros(len(self.indices), dimensions))
        self.db = nn.Parameter(torch.zeros(len(self.indices)))

    def forward(self, data, ids):
        base = data["vol"][ids]
        logits = torch.logit(base[..., self.indices].clamp(1e-7, 1 - 1e-7))
        delta = F.linear(data["h"][ids], self.dw, self.db)
        changed = torch.sigmoid(logits + delta)
        muscles = base.clone()
        muscles[..., self.indices] = changed
        total = (muscles + data["lim"][ids]).clamp(0, 1)
        return self.projector(total, data["jaw"][ids]), (changed - base[..., self.indices])


def aggregate(rows, data, faces, part):
    records = data["record"].cpu().numpy()
    truth = data["truth"].cpu().numpy()
    observed, estimated = {}, {}
    mae = defaultdict(list)
    for rec, r in enumerate(rows):
        if r["part"] != part:
            continue
        ix = records == rec
        key = (r["speaker"], r["label"])
        observed.setdefault(key, []).append(truth[ix].mean(0))
        estimated.setdefault(key, []).append(faces[ix].mean(0))
        mae[key].append(float(np.abs(faces[ix] - truth[ix]).mean()))
    obs = {k: np.mean(v, axis=0) for k, v in observed.items()}
    est = {k: np.mean(v, axis=0) for k, v in estimated.items()}
    actors = sorted({actor for actor, label in obs})
    per = {}
    for label in LABELS:
        keys = [(p, label) for p in actors if (p, label) in obs and (p, "neutral") in obs]
        if not keys:
            continue
        dt = np.stack([obs[k] - obs[k[0], "neutral"] for k in keys])
        dp = np.stack([est[k] - est[k[0], "neutral"] for k in keys])
        per[label] = dict(
            actors=len(keys),
            clips=sum(len(observed[k]) for k in keys),
            mae=float(np.mean([np.mean(mae[k]) for k in keys])),
            contrast_mae=float(np.abs(dt - dp).mean()),
            human_amplitude=float(np.abs(dt).mean()),
            model_amplitude=float(np.abs(dp).mean()),
        )
    comparisons = []
    for p in actors:
        if (p, "fear") not in obs or (p, "surprise") not in obs:
            continue
        a = obs[p, "fear"] - obs[p, "surprise"]
        b = est[p, "fear"] - est[p, "surprise"]
        comparisons.append(
            dict(
                speaker=p,
                cosine=float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)),
                reference_l1=float(np.abs(a).mean()),
                model_l1=float(np.abs(b).mean()),
            )
        )
    macro = float(np.mean([v["mae"] for v in per.values()]))
    contrast = float(np.mean([v["contrast_mae"] for k, v in per.items() if k != "neutral"]))
    return dict(
        macro_mae=macro,
        contrast_mae=contrast,
        selection_score=macro + contrast,
        fear_surprise=comparisons,
        labels=per,
    )


def export(net, path):
    width = net.d_model
    torch.onnx.export(
        net,
        (torch.zeros(1, 8, 67), torch.zeros(1, 14), torch.zeros(2, 1, width)),
        str(path),
        input_names=["audio", "affect", "state"],
        output_names=["motion_60", "limbic_43", "next_state"],
        dynamic_axes={
            "audio": {0: "batch", 1: "frames_30"},
            "affect": {0: "batch"},
            "state": {1: "batch"},
            "motion_60": {0: "batch", 1: "frames_60"},
            "limbic_43": {0: "batch", 1: "frames_60"},
            "next_state": {1: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )


def train(device, *, cache=CACHE, report=REPORT, output_dir=CANDIDATE, compare_training_mean=False,
          checkpoints=(8, 16, 32, 64, 96, 160)):
    if not checkpoints or sorted(set(checkpoints)) != list(checkpoints) or checkpoints[0] < 1:
        raise ValueError("Validation checkpoints must be positive and strictly increasing")
    torch.manual_seed(8173)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)
        torch.backends.cuda.matmul.allow_tf32 = False
    rows = read(report / "prepared.json")
    mapping = read(report / "mapping.json")
    channels = [i for i, name in enumerate(FACE) if name in mapping["retained"] and name.startswith(REGIONS)]
    if not channels:
        raise ValueError("No validated expression observations")
    ck = torch.load(BASE, map_location="cpu", weights_only=True)
    model = load_model(ck).to(device)
    engine = V10PerformanceEngine()
    projector = FaceProjector(engine, channels).to(device)
    data = precompute(model, rows, device, channels, cache=cache)
    pilot = Pilot(projector, model.d_model).to(device)
    indices = data["record"]
    rng = np.random.default_rng(8173)
    all_ix = torch.arange(len(indices), device=device)

    def predictions():
        with torch.no_grad():
            return torch.cat([pilot(data, ix)[0] for ix in all_ix.split(128)]).cpu().numpy()

    baseline = predictions()
    # Check numerical agreement against both adjacent native production frames before fitting.
    ms = (data["vol"][:4] + data["lim"][:4]).clamp(0, 1).cpu().numpy()
    jaw = data["jaw"][:4].cpu().numpy()
    reference = engine.project_to_arkit51(
        ms[:, 1:].reshape(-1, 43),
        jaw[:, 1:].reshape(-1, 3),
        np.diff(ms, axis=1).reshape(-1, 43) * 60,
        np.diff(jaw, axis=1).reshape(-1, 3) * 60,
    )
    parity = float(np.abs(reference[:, channels].reshape(4, 2, -1).mean(1) - baseline[:4]).max())
    if parity > 1e-4:
        raise ValueError(f"Native projection mismatch {parity}")
    # Balance classes, then actors, then complete recordings; a long take cannot dominate.
    train_ids = [i for i, r in enumerate(rows) if r["part"] == "train"]
    pools = defaultdict(lambda: defaultdict(list))
    for i in train_ids:
        pools[rows[i]["label"]][rows[i]["speaker"]].append(i)
    frame_ids = [torch.where(indices == i)[0].cpu().numpy() for i in range(len(rows))]
    opt = torch.optim.Adam([pilot.dw, pilot.db], lr=0.00035)
    trials = []
    best = None
    for step in range(1, checkpoints[-1] + 1):
        batch = []
        for label, people in pools.items():
            for person, clips in people.items():
                rec = int(rng.choice(clips))
                batch.extend(rng.choice(frame_ids[rec], size=5).tolist())
        chosen = torch.tensor(batch, device=device)
        pred, movement = pilot(data, chosen)
        loss = F.smooth_l1_loss(pred, data["truth"][chosen], beta=0.06) + 0.22 * movement.square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([pilot.dw, pilot.db], 0.6)
        opt.step()
        if step not in checkpoints:
            continue
        metrics = aggregate(rows, data, predictions(), "dev")
        trials.append(dict(step=step, **metrics))
        if best is None or metrics["selection_score"] < best[0]:
            best = (
                metrics["selection_score"],
                step,
                pilot.dw.detach().cpu().clone(),
                pilot.db.detach().cpu().clone(),
            )
    _, best_step, dw, db = best
    with torch.no_grad():
        pilot.dw.copy_(dw)
        pilot.db.copy_(db)
    candidate = predictions()
    state = copy.deepcopy(ck["state_dict"])
    state["head_vol_muscles.weight"][MUSCLES] += dw
    state["head_vol_muscles.bias"][MUSCLES] += db
    tuned = {"state_dict": state, "config": ck["config"]}
    output_dir.mkdir(parents=True, exist_ok=True)
    pt = output_dir / "v10-dualpath-60hz.pt"
    onnx = pt.with_suffix(".onnx")
    torch.save(tuned, pt)
    exported = load_model(tuned)
    export(exported, onnx)
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx), opts, providers=["CPUExecutionProvider"])
    original = ort.InferenceSession(str(MODELS / onnx.name), opts, providers=["CPUExecutionProvider"])
    export_parity = protected_delta = 0.0
    rest = [i for i in range(60) if i not in MUSCLES]
    for size in (1, 8, 31):
        au = torch.tensor(rng.normal(size=(1, size, 67)).astype("f4"))
        aff = torch.from_numpy(vectors()["fear"][None])
        st = torch.zeros(2, 1, model.d_model)
        args = {"audio": au.numpy(), "affect": aff.numpy(), "state": st.numpy()}
        old = original.run(None, args)
        new = sess.run(None, args)
        with torch.no_grad():
            ref = exported(au, aff, st)
        export_parity = max(export_parity, max(float(np.abs(m.numpy() - n).max()) for m, n in zip(ref, new)))
        protected_delta = max(
            protected_delta,
            float(np.abs(old[0][..., rest] - new[0][..., rest]).max()),
            float(np.abs(old[1] - new[1]).max()),
            float(np.abs(old[2] - new[2]).max()),
        )
    if export_parity > 1e-4 or protected_delta > 1e-4:
        raise ValueError(f"Export or protected-channel regression: {export_parity}, {protected_delta}")
    summary = dict(
        original_sha256=digest(BASE),
        files={p.name: digest(p) for p in (pt, onnx)},
        seed=8173,
        selection="minimum development macro channel MAE plus emotion-minus-neutral MAE",
        selected_step=best_step,
        device=str(device),
        channels=[FACE[i] for i in channels],
        updated_muscles=[n for n, i in MUSCLE_INDEX.items() if i in MUSCLES],
        native_projection_parity=parity,
        onnx_parity=export_parity,
        protected_onnx_delta=protected_delta,
        trials=trials,
    )
    comparisons = [("original", baseline), ("candidate", candidate)]
    if compare_training_mean:
        train_mask = np.isin(data["record"].cpu().numpy(), train_ids)
        mean_face = data["truth"].cpu().numpy()[train_mask].mean(axis=0)
        comparisons.append(("training_mean", np.broadcast_to(mean_face, baseline.shape)))
    for part in ("train", "dev", "test"):
        summary[part] = {
            name: aggregate(rows, data, x, part)
            for name, x in comparisons
        }
    write(report / "fit.json", summary)
    print(
        "Candidate",
        best_step,
        "held-out",
        [(k, v["macro_mae"], v["contrast_mae"], v["fear_surprise"]) for k, v in summary["test"].items()],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train(torch.device(parser.parse_args().device))
