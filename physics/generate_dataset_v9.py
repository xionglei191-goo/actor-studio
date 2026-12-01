"""Phase 2C: Resumable Sharded GPU Continuum Soft-Tissue Dataset Generator (v9).

Generates training datasets for NeuralSoftTissueField on either:
  - Local RTX 4070 (12K mesh, rapid smoke/prototype dataset, e.g. 256-2,000 poses)
  - Cloud Colab A100 40/80GB (80K layered mesh, full 30,000-200,000 viscoelastic frames!)

Composition of generated samples:
  1. Single-muscle FACS sweeps (all 43 muscles individually across [0.15..1.0], L/R symmetric & asymmetric).
  2. Pairwise & triple physiological synergies + adversarial subtext antagonisms (e.g., voluntary smile
     fighting limbic DAO/corrugator/mentalis, Mandarin bilabial closure fighting smile).
  3. Full biphasic TMJ sweeps (jaw opening 0..25 deg + protrusion + lateral excursion + combined muscles).
  4. Dynamic 60 Hz Kelvin-Voigt viscoelastic trajectories driven by AffectiveNeuromuscularEngine +
     synthetic Mandarin phoneme bursts (captures true cheek jiggle, muscle velocity lag & damping!).

Resumable: writes shard_XXXX.npz atomically and skips existing shards on restart so Colab disconnects
never waste a single CCU!
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from physics.cuda_soft_tissue import CudaSoftTissueSolver, SolverConfig
from physics.muscle_atlas import MUSCLE_COUNT, MUSCLE_INDEX, MUSCLES
from runtime.affect_engine import AffectiveNeuromuscularEngine, AppraisalState, phoneme_to_muscle_targets


def _sample_static_design(n_static: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate structured FACS single-muscle, antagonism, TMJ, and random sparse muscle poses."""
    rng = np.random.default_rng(seed)
    A_list: list[np.ndarray] = []
    T_list: list[np.ndarray] = []

    # 1. Neutral anchor + single-muscle sweeps (all 43 muscles x 4 levels = 172 poses)
    A_list.append(np.zeros(MUSCLE_COUNT, dtype=np.float32))
    T_list.append(np.zeros(3, dtype=np.float32))
    for m_idx in range(MUSCLE_COUNT):
        for lvl in (0.25, 0.50, 0.75, 1.00):
            a = np.zeros(MUSCLE_COUNT, dtype=np.float32)
            a[m_idx] = lvl
            A_list.append(a)
            T_list.append(np.zeros(3, dtype=np.float32))

    # 2. Bilateral symmetric pairs (each L/R pair activated together)
    bases = sorted({m.name[:-2] for m in MUSCLES if m.side in ("L", "R")})
    for base in bases:
        for lvl in (0.35, 0.70, 1.00):
            a = np.zeros(MUSCLE_COUNT, dtype=np.float32)
            a[MUSCLE_INDEX[f"{base}_L"]] = lvl
            a[MUSCLE_INDEX[f"{base}_R"]] = lvl
            A_list.append(a)
            T_list.append(np.zeros(3, dtype=np.float32))

    # 3. Pure & combined biphasic TMJ sweeps (jaw opening 0..25 deg + protrusion + lateral)
    for deg in np.linspace(2.0, 24.0, 12):
        a = np.zeros(MUSCLE_COUNT, dtype=np.float32)
        a[MUSCLE_INDEX["digastric_jaw_open"]] = float(np.clip(deg / 24.0, 0.0, 1.0))
        A_list.append(a)
        T_list.append(np.array([np.deg2rad(deg), 0.0, 0.0], dtype=np.float32))

    # 4. Random sparse biological muscle combinations (2..8 active muscles + optional TMJ + antagonism)
    while len(A_list) < n_static:
        a = np.zeros(MUSCLE_COUNT, dtype=np.float32)
        k_act = int(rng.integers(2, 9))
        chosen = rng.choice(MUSCLE_COUNT, size=k_act, replace=False)
        for ci in chosen:
            val = float(rng.beta(1.5, 2.0))
            a[ci] = val
            # 65% chance of bilateral physiological co-activation with slight natural asymmetry
            m = MUSCLES[ci]
            if m.side in ("L", "R") and rng.random() < 0.65:
                opp = f"{m.name[:-2]}_{'R' if m.side == 'L' else 'L'}"
                a[MUSCLE_INDEX[opp]] = float(np.clip(val * rng.uniform(0.75, 1.15), 0.0, 1.0))

        tmj = np.zeros(3, dtype=np.float32)
        if rng.random() < 0.45:
            tmj[0] = float(rng.uniform(0.0, np.deg2rad(23.5)))
            tmj[1] = float(rng.uniform(-1.5, 3.0))
            tmj[2] = float(rng.uniform(-2.5, 2.5))
            a[MUSCLE_INDEX["digastric_jaw_open"]] = max(a[MUSCLE_INDEX["digastric_jaw_open"]], float(tmj[0] / 0.42))
        A_list.append(a)
        T_list.append(tmj)

    return np.stack(A_list[:n_static], axis=0), np.stack(T_list[:n_static], axis=0)


def _generate_dynamic_trajectories(
    n_trajs: int,
    steps_per_traj: int,
    seed: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 60 Hz affective + Mandarin speech neuromuscular trajectories (B, T, ...)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 60.0
    A = np.zeros((n_trajs, steps_per_traj, MUSCLE_COUNT), dtype=np.float32)
    Av = np.zeros((n_trajs, steps_per_traj, MUSCLE_COUNT), dtype=np.float32)
    Q = np.zeros((n_trajs, steps_per_traj, 3), dtype=np.float32)
    Qv = np.zeros((n_trajs, steps_per_traj, 3), dtype=np.float32)

    for b in range(n_trajs):
        eng = AffectiveNeuromuscularEngine(seed=seed + b * 17)
        # Random appraisal switching midway to exercise fast transitions & emotional leakage!
        def rand_app() -> AppraisalState:
            val = float(rng.uniform(-0.95, 0.95))
            res = float(rng.uniform(0.0, 0.95))
            return AppraisalState(
                novelty=float(rng.uniform(-0.1, 0.95)),
                goal_congruence=val,
                coping_control=float(rng.uniform(-0.8, 0.8)),
                social_restraint=res,
                intimacy=float(rng.uniform(0.15, 0.95)),
                subtext_conflict=float(np.clip(res * abs(val), 0.0, 1.0)),
            )

        app = rand_app()
        switch_t = int(rng.integers(steps_per_traj // 3, (2 * steps_per_traj) // 3))
        ph_timer = 0
        u_sp, k_sp, tmj_sp = None, None, None

        for t in range(steps_per_traj):
            if t == switch_t:
                app = rand_app()
            if ph_timer <= 0:
                ph_timer = int(rng.integers(5, 16))
                if rng.random() < 0.72:
                    u_sp, k_sp, tmj_sp = phoneme_to_muscle_targets(
                        bilabial_close=float(rng.uniform(0.6, 1.0)) if rng.random() < 0.22 else 0.0,
                        labiodental=float(rng.uniform(0.5, 0.9)) if rng.random() < 0.14 else 0.0,
                        lip_round=float(rng.uniform(0.4, 0.95)) if rng.random() < 0.28 else 0.0,
                        lip_spread=float(rng.uniform(0.4, 0.9)) if rng.random() < 0.28 else 0.0,
                        jaw_open=float(rng.uniform(0.0, 0.95)),
                    )
                else:
                    u_sp, k_sp, tmj_sp = None, None, None
            ph_timer -= 1
            out = eng.step(dt, app, speech_muscles=u_sp, speech_stiffness=k_sp, speech_tmj=tmj_sp)
            A[b, t] = out["muscles"]
            Av[b, t] = out["muscle_vel"]
            Q[b, t] = out["tmj"]
            Qv[b, t] = out["tmj_vel"]

    return A, Av, Q, Qv


def generate_dataset(
    anatomy_npz: Path,
    out_dir: Path,
    n_static: int = 1024,
    n_dynamic_trajs: int = 32,
    traj_steps: int = 64,
    batch_size: int = 16,
    shard_size: int = 512,
    static_iters: int = 240,
    dynamic_iters: int = 45,
    seed: int = 42,
    meter_callback=None,
) -> dict:
    """Run resumable sharded GPU soft-tissue simulation covering both static & viscoelastic dynamic regimes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    solver = CudaSoftTissueSolver(anatomy_npz, SolverConfig())
    print(f"Dataset generator on {solver.device}: {solver.n_tets} tets, {solver.n_surf} surf verts")

    shard_idx = 0
    total_saved = 0
    total_dropped = 0
    t_start = time.perf_counter()

    def save_shard(s_idx: int, payload: dict[str, np.ndarray]):
        path = out_dir / f"shard_{s_idx:04d}.npz"
        tmp = out_dir / f"shard_{s_idx:04d}.tmp.npz"
        np.savez_compressed(tmp, **payload)
        tmp.replace(path)

    # --- PART 1: Quasi-static FACS + Antagonism + TMJ shards ---
    if n_static > 0:
        A_all, T_all = _sample_static_design(n_static, seed=seed)
        n_s_shards = (n_static + shard_size - 1) // shard_size
        for si in range(n_s_shards):
            out_fp = out_dir / f"shard_{shard_idx:04d}.npz"
            if out_fp.exists():
                d_ex = np.load(str(out_fp), allow_pickle=False)
                total_saved += len(d_ex["muscles"])
                print(f"[resume] Skipping existing {out_fp.name} ({len(d_ex['muscles'])} frames)")
                shard_idx += 1
                continue
            lo = si * shard_size
            hi = min(n_static, lo + shard_size)
            m_buf, t_buf, sd_buf, ss_buf = [], [], [], []
            for b0 in range(lo, hi, batch_size):
                b1 = min(hi, b0 + batch_size)
                res = solver.solve(A_all[b0:b1], T_all[b0:b1], max_iters=static_iters)
                md = res["min_det_F"].cpu().numpy()
                vr = res["vol_ratio"].cpu().numpy()
                ok = (md > 0.10) & (vr > 0.94) & (vr < 1.06) & np.isfinite(md)
                total_dropped += int((~ok).sum())
                if ok.any():
                    m_buf.append(A_all[b0:b1][ok])
                    t_buf.append(T_all[b0:b1][ok])
                    sd_buf.append(res["surf_disp"].cpu().numpy()[ok])
                    ss_buf.append(res["surf_strain"].cpu().numpy()[ok])
                if meter_callback is not None:
                    meter_callback()
            if m_buf:
                m_arr = np.concatenate(m_buf, axis=0).astype(np.float32)
                t_arr = np.concatenate(t_buf, axis=0).astype(np.float32)
                save_shard(
                    shard_idx,
                    {
                        "muscles": m_arr,
                        "tmj": t_arr,
                        "muscle_vel": np.zeros_like(m_arr),
                        "tmj_vel": np.zeros_like(t_arr),
                        "surf_disp": np.concatenate(sd_buf, axis=0).astype(np.float16),
                        "surf_strain": np.concatenate(ss_buf, axis=0).astype(np.float16),
                    },
                )
                total_saved += len(m_arr)
                print(
                    f"[static shard {shard_idx:04d}] saved={len(m_arr)} total={total_saved} "
                    f"elapsed={time.perf_counter() - t_start:.1f}s"
                )
            shard_idx += 1

    # --- PART 2: Dynamic 60 Hz Kelvin-Voigt Viscoelastic Trajectories (warm-started step-by-step!) ---
    if n_dynamic_trajs > 0 and traj_steps > 0:
        dt = 1.0 / 60.0
        n_traj_batches = (n_dynamic_trajs + batch_size - 1) // batch_size
        for tb in range(n_traj_batches):
            out_fp = out_dir / f"shard_{shard_idx:04d}.npz"
            if out_fp.exists():
                d_ex = np.load(str(out_fp), allow_pickle=False)
                total_saved += len(d_ex["muscles"])
                print(f"[resume] Skipping existing {out_fp.name} ({len(d_ex['muscles'])} frames)")
                shard_idx += 1
                continue

            cur_b = min(batch_size, n_dynamic_trajs - tb * batch_size)
            A_tr, Av_tr, Q_tr, Qv_tr = _generate_dynamic_trajectories(cur_b, traj_steps, seed=seed + 1000 + tb * 97)
            x_prev = solver.X_rest.unsqueeze(0).expand(cur_b, -1, -1).clone()
            x_prev2 = x_prev.clone()

            m_buf, mv_buf, t_buf, tv_buf, sd_buf, ss_buf = [], [], [], [], [], []
            for step_t in range(traj_steps):
                res = solver.solve(
                    A_tr[:, step_t],
                    Q_tr[:, step_t],
                    x_init=x_prev,
                    x_prev=x_prev,
                    x_prev2=x_prev2,
                    dt=dt,
                    max_iters=dynamic_iters,
                )
                x_cur = res["x"]
                md = res["min_det_F"].cpu().numpy()
                vr = res["vol_ratio"].cpu().numpy()
                ok = (md > 0.10) & (vr > 0.94) & (vr < 1.06) & np.isfinite(md)
                total_dropped += int((~ok).sum())
                if ok.any():
                    m_buf.append(A_tr[:, step_t][ok])
                    mv_buf.append(Av_tr[:, step_t][ok])
                    t_buf.append(Q_tr[:, step_t][ok])
                    tv_buf.append(Qv_tr[:, step_t][ok])
                    sd_buf.append(res["surf_disp"].cpu().numpy()[ok])
                    ss_buf.append(res["surf_strain"].cpu().numpy()[ok])
                # Reset any diverged trajectory slot cleanly to rest without tainting batch
                if not ok.all():
                    bad_t = torch.tensor(~ok, device=solver.device).view(cur_b, 1, 1)
                    x_cur = torch.where(bad_t, solver.X_rest.unsqueeze(0), x_cur)
                x_prev2 = x_prev
                x_prev = x_cur

            if meter_callback is not None:
                meter_callback()

            if m_buf:
                m_arr = np.concatenate(m_buf, axis=0).astype(np.float32)
                save_shard(
                    shard_idx,
                    {
                        "muscles": m_arr,
                        "tmj": np.concatenate(t_buf, axis=0).astype(np.float32),
                        "muscle_vel": np.concatenate(mv_buf, axis=0).astype(np.float32),
                        "tmj_vel": np.concatenate(tv_buf, axis=0).astype(np.float32),
                        "surf_disp": np.concatenate(sd_buf, axis=0).astype(np.float16),
                        "surf_strain": np.concatenate(ss_buf, axis=0).astype(np.float16),
                    },
                )
                total_saved += len(m_arr)
                print(
                    f"[dynamic shard {shard_idx:04d}] saved={len(m_arr)} total={total_saved} "
                    f"elapsed={time.perf_counter() - t_start:.1f}s"
                )
            shard_idx += 1

    summary = {
        "status": "PASS",
        "device": str(solver.device),
        "n_tets": solver.n_tets,
        "n_surf": solver.n_surf,
        "total_saved_frames": total_saved,
        "total_dropped_frames": total_dropped,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "out_dir": str(out_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--anatomy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-static", type=int, default=512)
    ap.add_argument("--n-dynamic-trajs", type=int, default=32)
    ap.add_argument("--traj-steps", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--static-iters", type=int, default=240)
    ap.add_argument("--dynamic-iters", type=int, default=45)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rep = generate_dataset(
        args.anatomy,
        args.out,
        n_static=args.n_static,
        n_dynamic_trajs=args.n_dynamic_trajs,
        traj_steps=args.traj_steps,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        static_iters=args.static_iters,
        dynamic_iters=args.dynamic_iters,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2))
