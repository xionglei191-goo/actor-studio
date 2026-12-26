"""Compare short and multi-session training at equal optimizer budget. All splits are by recording."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov
from scipy.ndimage import gaussian_filter1d

from runtime.rig import ROOT
from training.fit_personal_motion import (
    Adapter,
    calibrate,
    digest,
    names,
    objective,
    save,
    scale,
    summary,
)
from training.long_motion_data import intervals

SEED = 23
WIDTH = 32
STEPS = 1200
SEQ = 180
BURN = 30
BATCH = 40


def load_take(folder, key):
    with np.load(folder / f"{key}-ready.npz") as f:
        return {k: f[k] for k in ("z", "target", "m", "quiet", "x")}


def cut_short(first):
    # Reserve exactly 135 seconds of valid ticks. Never concatenate separated regions.
    stop = np.flatnonzero(first["m"][:, 0])[135 * 30 - 1] + 1
    return {k: v[:stop] for k, v in first.items()}


def prior(z, conf):
    out = np.zeros((len(z), 6), np.float32)
    out[:, :3] = z[:, :3] * conf["gain"] + conf["bias"]
    return out


def norm(z, conf):
    return np.clip((z - conf["xm"]) / conf["xs"], -4.0, 4.0).astype("f")


def get_config(takes):
    z, y, m = [np.concatenate([t[q] for t in takes]) for q in ("z", "target", "m")]
    good = z[m[:, 0]]
    sy = np.maximum([y[m[:, j], j].std() for j in range(6)], 0.04).astype("f")
    gain, bias = calibrate(z, y, m)
    return {"xm": good.mean(0), "xs": np.maximum(good.std(0), 0.03), "ys": sy, "gain": gain, "bias": bias}


def candidates(take):
    # Never cross a change of recording or let masked ticks contribute to a loss.
    flag = take["m"][:, 0]
    acc = np.r_[0, flag.cumsum()]
    count = acc[SEQ:] - acc[BURN : len(acc) - SEQ + BURN]
    return np.flatnonzero(count >= (SEQ - BURN) * 0.35)


def run_fit(takes, device):
    cfg = get_config(takes)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    samples = []
    offset = 0
    pieces = []
    for t in takes:
        z = t["z"]
        pieces.append(np.c_[norm(z, cfg), (t["target"] - prior(z, cfg)) / cfg["ys"], t["m"]].astype("f"))
        samples.append(candidates(t) + offset)
        offset += len(z)
    data = torch.from_numpy(np.vstack(pieces)).to(device)
    starts = np.concatenate(samples)
    if len(starts) < 10:
        raise ValueError("No usable training windows")
    net = Adapter(WIDTH).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.012)
    candidates_out = []
    for step in range(1, STEPS + 1):
        ids = rng.choice(starts, BATCH)[:, None] + np.arange(SEQ)
        batch = data[torch.as_tensor(ids, device=device)]
        tx, ty, mask = batch.split([15, 6, 6], dim=2)
        mask = mask.clone()
        mask[:, :BURN] = 0
        pred = net(tx)
        err = objective(ty, pred, mask)
        opt.zero_grad(set_to_none=True)
        err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step in (10, 30, 60, 100) or step % 80 == 0:
            state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
            candidates_out.append((step, float(err.detach()), state))
        if step % 200 == 0:
            print("trained", step, round(float(err.detach()), 4), flush=True)
    return cfg, candidates_out


def model(state, device):
    net = Adapter(WIDTH)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    return net.eval().to(device)


@torch.no_grad()
def forward(state, z, cfg, device):
    """Evaluate a full recording in original order. Include recurrent context across chunks."""
    net = model(state, device)
    h = None
    result = []
    x = torch.from_numpy(norm(z, cfg)).to(device)
    for frame in x.split(1200):
        out, h = net.gru(frame[None], h)
        result.append(net.out(out)[0].cpu().numpy())
    return np.concatenate(result) * cfg["ys"]


@torch.no_grad()
def choose(cfg, states, dev, device):
    # Score consecutive independent validation windows with a 2 s burn-in. Evaluate the
    # selected checkpoint on the continuous held-out stream afterwards.
    z = dev["z"]
    y = dev["target"]
    m = dev["m"]
    offset = 60
    start = np.arange(0, len(z) - 300 + 1, 240)
    index = start[:, None] + np.arange(300)
    windows = torch.from_numpy(norm(z, cfg)[index]).to(device)
    target = ((y - prior(z, cfg)) / cfg["ys"])[index]
    mask = m[index].astype("f")
    mask[:, :offset] = 0

    def robust(delta):
        values = np.sqrt(delta**2 + 0.025)
        return (values * mask).sum((0, 1)) / np.maximum(1, mask.sum((0, 1)))

    logs = []
    best = None
    for step, loss, state in states:
        net = model(state, device)
        p = torch.cat([net(a) for a in windows.split(100)]).cpu().numpy()
        errors = np.vstack([robust(target - s * p) for s in [0, 0.25, 0.5, 0.75, 1.0]])
        weights = (errors.argmin(0) / 4).astype("f")
        score = float(errors.min(0).mean())
        logs.append({"step": step, "train_batch_loss": loss, "validation": score, "weights": weights})
        if best is None or score < best[0]:
            best = (score, step, state, weights)
    return best, logs


def regime(takes, results, quiet):
    """Fit residual motion only from contiguous observed intervals in a given state."""
    ids = np.array([0, 1, 3, 4, 5])
    histories = []
    total = 0
    for t, result in zip(takes, results, strict=True):
        err = (t["target"] - result)[:, ids] * scale[ids]
        valid = t["m"][:, 0] & (t["quiet"] == quiet)
        for start, end in intervals(valid):
            if end - start < 24:
                continue
            seg = err[start:end].copy()
            ok = t["m"][start:end, 1]
            if ok.sum() < 3:
                continue
            seg[:, 1] = np.interp(np.arange(len(seg)), np.flatnonzero(ok), seg[ok, 1])
            # No filtering across a cut, dropped face, speech boundary or excluded gesture.
            seg = gaussian_filter1d(seg, 2.4, axis=0, mode="nearest")[3::6]
            histories.append(np.c_[seg[:-2], seg[1:-1], seg[2:]])
            total += len(seg)
    if not histories:
        raise ValueError("Insufficient contiguous motion for regime")
    triads = np.vstack(histories)
    unit = np.maximum(np.std(triads.reshape(-1, 5), axis=0), 1.0e-4)
    triads = triads / np.tile(unit, 3)
    triads = np.clip(triads, -3.0, 3.0)
    X = triads[:, [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]]
    y = triads[:, 10:]
    for lam in (0.015, 0.05, 0.15, 0.35, 1.0):
        A = np.linalg.solve(X.T @ X + lam * len(X) * np.eye(10), X.T @ y)
        M = np.vstack([A.T, np.column_stack([np.eye(5), np.zeros((5, 5))])])
        radius = float(max(abs(np.linalg.eigvals(M))))
        if radius < 0.96:
            break
    if radius >= 0.96:
        raise ValueError("Autoregression is unstable")
    covariance = np.cov((y - X @ A).T)
    B = np.linalg.cholesky(covariance + 1.0e-6 * np.eye(5))
    Q = np.zeros((10, 10))
    Q[:5, :5] = B @ B.T
    sd = np.sqrt(np.diag(solve_discrete_lyapunov(M, Q))[:5])
    return {"A": A, "B": B, "scale": unit / sd, "radius": radius}, {
        "segments": len(histories),
        "ticks_5hz": total,
        "usable_transitions": len(y),
        "std": unit,
        "radius": radius,
    }


def make_profile(takes, cfg, state, weights, device):
    predicted = [prior(t["z"], cfg) + forward(state, t["z"], cfg, device) * weights for t in takes]
    speaking, active_stats = regime(takes, predicted, False)
    pause, pause_stats = regime(takes, predicted, True)
    cfg = {
        **cfg,
        **state,
        "weights": weights,
        "version": 1,
        "names": names,
        "scale": scale,
        "base_hash": digest(ROOT / "assets/expression-dynamics.npz"),
        "tempo_hz": 5,
        "var_ids": np.array([0, 1, 3, 4, 5]),
        "regime_version": 1,
        **{"var_" + k: v for k, v in speaking.items()},
        **{"quiet_" + k: v for k, v in pause.items()},
    }
    return cfg, {"speaking": active_stats, "quiet": pause_stats}


def compare(test, chosen, device, folder):
    z = test["z"]
    y = test["target"]
    m = test["m"]
    frozen = np.c_[z[:, :3], np.zeros((len(z), 3), "f")]
    methods = {"frozen": frozen}
    for name, (cfg, state, w) in chosen.items():
        base = prior(z, cfg)
        if name == "long":
            methods["linear"] = base
        methods[name] = base + forward(state, z, cfg, device) * w
    report = {}
    for role, keep in [
        ("all", m),
        ("quiet", m & test["quiet"][:, None]),
        ("speech", m & ~test["quiet"][:, None]),
    ]:
        report[role] = {k: summary(y, v, keep) for k, v in methods.items()}
    blocks = []
    for start in range(0, len(y), 30 * 60):
        sl = slice(start, start + 30 * 60)
        if m[sl].sum(0).min() < 90:
            continue
        metrics = {k: summary(y[sl], v[sl], m[sl])["face_mae"] for k, v in methods.items()}
        blocks.append(dict(start_s=start // 30, **metrics))
    report["minute_blocks"] = blocks
    report["improved_minutes"] = sum(p["long"] < p["short"] for p in blocks)
    np.savez_compressed(folder / "heldout.npz", **methods)
    print("test", [(k, round(v["face_mae"], 5)) for k, v in report["all"].items()], flush=True)
    save(folder / "scores.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--sessions", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--phase", choices=["fit", "select", "test", "all"], default="all")
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    sessions = json.loads(a.sessions.read_bytes())
    if (
        len({i["id"] for i in sessions.values()}) != len(sessions)
        or len({i["channel_id"] for i in sessions.values()}) != 1
    ):
        p.error("Expected separate recordings from a single channel")
    keys = [k for k, r in sessions.items() if r["role"] == "train"]
    (devkey,) = [k for k, r in sessions.items() if r["role"] == "validation"]
    (testkey,) = [k for k, r in sessions.items() if r["role"] == "test"]
    if a.phase != "test":
        takes = [load_take(a.folder, k) for k in keys]
        groups = {"short": [cut_short(takes[0])], "long": takes}
    if a.phase in ("fit", "all"):
        for name, group in groups.items():
            print("fitting", name, flush=True)
            cfg, states = run_fit(group, a.device)
            np.savez(a.output / f"{name}-base.npz", **cfg)
            for step, loss, state in states:
                np.savez(a.output / f"{name}-step-{step}.npz", loss=loss, **state)
    if a.phase in ("select", "all"):
        dev = load_take(a.folder, devkey)
        info = {
            "seed": SEED,
            "width": WIDTH,
            "params": sum(p.numel() for p in Adapter(WIDTH).parameters()),
            "steps": STEPS,
            "sequence": SEQ,
            "batch": BATCH,
            "burn": BURN,
            "training": keys,
            "validation": devkey,
            "test": testkey,
            "profiles": {},
        }
        for name, group in groups.items():
            cfg = dict(np.load(a.output / f"{name}-base.npz"))
            states = []
            for file in (a.output).glob(f"{name}-step-*.npz"):
                state = dict(np.load(file))
                states.append((int(file.stem.split("-")[-1]), float(state.pop("loss")), state))
            (score, step, state, weights), logs = choose(cfg, sorted(states), dev, a.device)
            print("chosen", name, step, weights, score, flush=True)
            profile, stats = make_profile(group, cfg, state, weights, a.device)
            np.savez_compressed(a.output / f"{name}.npz", **profile)
            info["profiles"][name] = {
                "train_seconds": sum(float(t["m"][:, 0].sum()) / 30 for t in group),
                "step": step,
                "weights": weights,
                "validation": score,
                "regimes": stats,
                "curve": logs,
            }
        save(a.output / "fit.json", info)
    if a.phase in ("test", "all"):
        selected = {}
        for name in ["short", "long"]:
            cfg = dict(np.load(a.output / f"{name}.npz"))
            state = {k: v for k, v in cfg.items() if k.startswith(("gru.", "out."))}
            selected[name] = (cfg, state, cfg["weights"])
        compare(load_take(a.folder, testkey), selected, a.device, a.output)


if __name__ == "__main__":
    main()
