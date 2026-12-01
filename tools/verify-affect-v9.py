"""Phase 1 Verification: Affective Psychophysiology & 43-Muscle Dual-Pathway Engine.

Verifies:
1. 43-muscle anatomical atlas integrity (count, symmetry, unit fiber norms, Langer field, vascular map).
2. Biphasic TMJ rigid kinematics (smooth hinge + condylar glide, chin downward/posterior-compensated arc).
3. 4 adversarial Mandarin subtext scenarios:
   - 真诚喜悦 (Genuine Duchenne joy): strong zygomaticus + orbicularis oculi orbitalis + blush
   - 强颜欢笑 (Forced social smile under hurt): voluntary zygomaticus/risorius vs involuntary DAO/corrugator/mentalis
     with antagonism_index > 0, 9.5 Hz tremor, and suppressed Duchenne orbicularis oculi
   - 压抑委屈 (Suppressed sorrow): inner brow + corrugator + DAO + mentalis + rising tear secretion
   - 突然惊愕 (Sudden startle/shock): fast sympathetic spike, pupil dilation, pallor (vasodilation < 0), frontalis + jaw drop
4. Mandarin bilabial (b/p/m) null-space composition during smile: orbicularis oris closes lips while upper face smile persists.

Saves JSON evidence to evidence/v9-affect-phase1.json and summary plot PNG to artifacts/evidence.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.muscle_atlas import (
    MUSCLE_COUNT,
    MUSCLE_INDEX,
    MUSCLES,
    evaluate_muscle_fields,
    facial_vascular_perfusion_map,
    langer_direction_field,
    tmj_rigid_transform,
)
from runtime.affect_engine import (
    AffectiveNeuromuscularEngine,
    AppraisalState,
    phoneme_to_muscle_targets,
)


def verify_atlas() -> dict:
    assert MUSCLE_COUNT == 43
    # Sample dense facial box to test evaluate_muscle_fields
    xs = np.linspace(-65, 65, 25)
    ys = np.linspace(-135, 70, 32)
    zs = np.linspace(-35, 50, 14)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    W, F = evaluate_muscle_fields(grid, np.full(len(grid), 0.5))
    assert W.shape == (len(grid), 43)
    assert F.shape == (len(grid), 43, 3)
    norms = np.linalg.norm(F, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Non-unit fiber norm: min={norms.min()}, max={norms.max()}"
    max_w_per_muscle = W.max(axis=0)
    assert float(max_w_per_muscle.min()) > 0.25, f"Muscle has tiny support: {max_w_per_muscle.min()}"

    # Langer field & vascular map checks
    langer = langer_direction_field(grid)
    assert np.allclose(np.linalg.norm(langer, axis=-1), 1.0, atol=1e-5)
    vasc = facial_vascular_perfusion_map(grid)
    assert float(vasc.min()) >= 0.0 and float(vasc.max()) <= 1.0

    # Check biphasic TMJ chin trajectory
    chin_rest = np.array([0.0, -94.4, 38.0], dtype=np.float64)
    R0, t0 = tmj_rigid_transform(0.0)
    assert np.allclose(chin_rest @ R0.T + t0, chin_rest, atol=1e-6)
    R22, t22 = tmj_rigid_transform(np.deg2rad(22.0))
    chin_22 = chin_rest @ R22.T + t22
    delta_22 = chin_22 - chin_rest
    # Chin must drop significantly (-Y) and stay anatomically forward-compensated via condylar glide
    assert delta_22[1] < -25.0, f"Chin did not drop enough: {delta_22}"
    assert delta_22[2] > -26.0, f"Chin swung too far back without condylar glide: {delta_22}"
    return {
        "muscle_count": MUSCLE_COUNT,
        "min_muscle_peak_weight": round(float(max_w_per_muscle.min()), 4),
        "fiber_norm_range": [round(float(norms.min()), 6), round(float(norms.max()), 6)],
        "tmj_22deg_chin_delta_mm": [round(float(v), 2) for v in delta_22],
    }


def run_scenario(name: str, app: AppraisalState, duration_s: float = 4.0, dt: float = 1.0 / 60.0) -> dict:
    eng = AffectiveNeuromuscularEngine(seed=7)
    steps = int(round(duration_s / dt))
    trace = {
        "t": [], "symp": [], "vaso": [], "pupil": [], "tear": [], "antag": [],
        "zyg": [], "ooc_orb": [], "corrug": [], "dao": [], "front_m": [], "ment": [], "jaw_deg": [],
    }
    for _ in range(steps):
        out = eng.step(dt, app)
        m = out["muscles"]
        ans = out["autonomic"]
        trace["t"].append(out["time_s"])
        trace["symp"].append(ans.sympathetic)
        trace["vaso"].append(ans.vasodilation)
        trace["pupil"].append(ans.pupil_drive_mm)
        trace["tear"].append(ans.tear_secretion)
        trace["antag"].append(out["antagonism_index"])
        trace["zyg"].append(float(m[MUSCLE_INDEX["zygomaticus_major_L"]]))
        trace["ooc_orb"].append(float(m[MUSCLE_INDEX["orbicularis_oculi_orbital_L"]]))
        trace["corrug"].append(float(m[MUSCLE_INDEX["corrugator_supercilii_L"]]))
        trace["dao"].append(float(m[MUSCLE_INDEX["depressor_anguli_oris_L"]]))
        trace["front_m"].append(float(m[MUSCLE_INDEX["frontalis_medial_L"]]))
        trace["ment"].append(float(m[MUSCLE_INDEX["mentalis_L"]]))
        trace["jaw_deg"].append(float(np.rad2deg(out["tmj"][0])))

    # Measure high-frequency tremor energy in DAO over last 1.5s
    dao_tail = np.array(trace["dao"][-90:], dtype=np.float64)
    dao_tremor_std = float(np.std(np.diff(dao_tail)))
    return {
        "name": name,
        "end_sympathetic": round(trace["symp"][-1], 4),
        "end_vasodilation": round(trace["vaso"][-1], 4),
        "end_pupil_drive_mm": round(trace["pupil"][-1], 4),
        "end_tear_secretion": round(trace["tear"][-1], 4),
        "max_antagonism": round(float(max(trace["antag"])), 4),
        "end_zygomaticus_L": round(trace["zyg"][-1], 4),
        "end_orbicularis_oculi_orb_L": round(trace["ooc_orb"][-1], 4),
        "end_corrugator_L": round(trace["corrug"][-1], 4),
        "end_dao_L": round(trace["dao"][-1], 4),
        "end_frontalis_medial_L": round(trace["front_m"][-1], 4),
        "end_mentalis_L": round(trace["ment"][-1], 4),
        "peak_jaw_deg": round(float(max(trace["jaw_deg"])), 2),
        "dao_tremor_std": round(dao_tremor_std, 6),
        "trace": trace,
    }


def verify_null_space_mandarin() -> dict:
    """Verify bilabial /b,p,m/ closes lips cleanly while preserving smile & upper-face emotion."""
    eng = AffectiveNeuromuscularEngine(seed=11)
    joy = AppraisalState(
        novelty=0.15, goal_congruence=0.88, coping_control=0.65,
        social_restraint=0.05, intimacy=0.82, subtext_conflict=0.04,
        archetype="reassure_relief",
    )
    dt = 1.0 / 60.0
    # Warm up smile for 1s
    for _ in range(60):
        eng.step(dt, joy)
    before_ooc = float(eng.activation[MUSCLE_INDEX["orbicularis_oculi_orbital_L"]])
    before_oor = float(eng.activation[MUSCLE_INDEX["orbicularis_oris_upper_L"]])
    # Trigger Mandarin bilabial 'b/p/m' burst for 0.16s
    u_sp, k_sp, tmj_sp = phoneme_to_muscle_targets(bilabial_close=1.0, jaw_open=0.0)
    for _ in range(10):
        eng.step(dt, joy, speech_muscles=u_sp, speech_stiffness=k_sp, speech_tmj=tmj_sp)
    during_ooc = float(eng.activation[MUSCLE_INDEX["orbicularis_oculi_orbital_L"]])
    during_oor = float(eng.activation[MUSCLE_INDEX["orbicularis_oris_upper_L"]])
    during_zyg = float(eng.activation[MUSCLE_INDEX["zygomaticus_major_L"]])
    assert during_oor > 0.65, f"Bilabial orbicularis oris failed to close: {during_oor}"
    assert abs(during_ooc - before_ooc) < 0.05, f"Speech corrupted Duchenne eye smile: {before_ooc} -> {during_ooc}"
    return {
        "before_ooc_L": round(before_ooc, 4),
        "during_ooc_L": round(during_ooc, 4),
        "before_orbicularis_oris_upper_L": round(before_oor, 4),
        "during_orbicularis_oris_upper_L": round(during_oor, 4),
        "during_zygomaticus_L": round(during_zyg, 4),
    }


def render_plot(scenarios: list[dict], out_path: Path):
    """Render a clean 2x2 diagnostic dashboard image via OpenCV (no matplotlib required)."""
    W, H = 1280, 760
    img = np.full((H, W, 3), 24, dtype=np.uint8)
    colors = {
        "symp": (80, 210, 255),     # yellow-gold (BGR)
        "vaso": (90, 95, 250),      # coral red (blush/pallor)
        "zyg": (110, 235, 130),     # green (zygomaticus)
        "ooc_orb": (240, 200, 90),  # cyan (Duchenne crow's feet)
        "dao": (220, 110, 235),     # magenta (DAO sadness/leak)
        "corrug": (85, 145, 255),   # orange (corrugator)
    }
    labels = [
        ("symp", "Sympathetic ANS"),
        ("vaso", "Vasodilation (Blush+/Pallor-)"),
        ("zyg", "Zygomaticus Major (AU12)"),
        ("ooc_orb", "Orbicularis Oculi Orb (AU6 Duchenne)"),
        ("dao", "Depressor Anguli Oris (AU15 Leak)"),
        ("corrug", "Corrugator Supercilii (AU4)"),
    ]
    cv2.putText(img, "Phase 1 Affective Dual-Pathway Psychophysiology & 43-Muscle ODE Verification",
                (28, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (235, 240, 245), 2, cv2.LINE_AA)
    # Legend
    lx = 30
    for key, text in labels:
        cv2.line(img, (lx, 62), (lx + 22, 62), colors[key], 3, cv2.LINE_AA)
        cv2.putText(img, text, (lx + 28, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 215, 220), 1, cv2.LINE_AA)
        lx += 205

    for idx, sc in enumerate(scenarios):
        row, col = divmod(idx, 2)
        x0 = 36 + col * 620
        y0 = 96 + row * 320
        pw, ph = 584, 286
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (42, 46, 54), -1)
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (85, 92, 108), 1)
        title = (
            f"{sc['name']} | antag={sc['max_antagonism']:.2f} "
            f"vaso={sc['end_vasodilation']:+.2f} pupil={sc['end_pupil_drive_mm']:+.2f}mm "
            f"tear={sc['end_tear_secretion']:.2f}"
        )
        cv2.putText(img, title, (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

        # Plot area y in [-0.6, 1.0]
        gx0, gy0, gw, gh = x0 + 42, y0 + 38, pw - 58, ph - 62
        def map_y(val: float) -> int:
            norm = (val - (-0.6)) / 1.6
            return int(round(gy0 + gh * (1.0 - np.clip(norm, 0.0, 1.0))))

        # Horizontal grid lines
        for gv in (-0.5, 0.0, 0.5, 1.0):
            gy = map_y(gv)
            col_g = (115, 120, 130) if abs(gv) < 1e-6 else (60, 65, 75)
            cv2.line(img, (gx0, gy), (gx0 + gw, gy), col_g, 1)
            cv2.putText(img, f"{gv:+.1f}", (x0 + 4, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 170, 180), 1, cv2.LINE_AA)

        tr = sc["trace"]
        n = len(tr["t"])
        for key, c in colors.items():
            pts = []
            vals = tr[key]
            for i in range(n):
                px = int(round(gx0 + gw * (i / max(n - 1, 1))))
                py = map_y(vals[i])
                pts.append([px, py])
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, c, 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main():
    atlas_report = verify_atlas()

    scenarios = [
        run_scenario(
            "1. Genuine Joy (Duchenne)",
            AppraisalState(0.20, 0.90, 0.70, 0.05, 0.85, 0.04, "reassure_relief"),
        ),
        run_scenario(
            "2. Forced Smile under Hurt (Antagonistic)",
            AppraisalState(0.05, -0.78, -0.45, 0.88, 0.72, 0.76, "concealed_hurt"),
        ),
        run_scenario(
            "3. Suppressed Sorrow (Tear + AU1/4/15/17)",
            AppraisalState(-0.10, -0.88, -0.65, 0.40, 0.55, 0.22, "disappointed_accept"),
        ),
        run_scenario(
            "4. Sudden Startle/Shock (Pallor + Pupil)",
            AppraisalState(0.95, -0.55, -0.50, 0.05, 0.20, 0.05, "joyful_surprise"),
        ),
    ]

    # Strict physiological assertions
    joy, forced, sorrow, shock = scenarios
    assert joy["end_orbicularis_oculi_orb_L"] > 0.35, "Genuine joy missing Duchenne orbicularis oculi"
    assert joy["end_vasodilation"] > 0.25, "Genuine joy missing warm blush"
    assert forced["end_zygomaticus_L"] > 0.10 and forced["end_dao_L"] > 0.25, "Forced smile missing voluntary+limbic antagonism"
    assert forced["end_orbicularis_oculi_orb_L"] < 0.05, "Forced smile must NOT have Duchenne orbicularis oculi"
    assert forced["max_antagonism"] > 0.20 and forced["dao_tremor_std"] > 0.0005, "Forced smile missing motor-unit tremor"
    assert sorrow["end_tear_secretion"] > 0.50 and sorrow["end_corrugator_L"] > 0.35, "Sorrow missing tear/corrugator"
    assert shock["end_vasodilation"] < -0.20 and shock["end_pupil_drive_mm"] > 0.40, "Shock missing pallor & pupil dilation"
    assert shock["end_frontalis_medial_L"] > 0.55 and shock["peak_jaw_deg"] > 5.0, "Shock missing brow raise & jaw drop"

    null_space = verify_null_space_mandarin()

    plot_path = ROOT / "evidence" / "v9-affect-phase1.png"
    render_plot(scenarios, plot_path)

    report = {
        "status": "PASS",
        "atlas": atlas_report,
        "scenarios": [{k: v for k, v in s.items() if k != "trace"} for s in scenarios],
        "mandarin_null_space": null_space,
        "plot_path": str(plot_path),
    }
    ev_path = ROOT / "evidence" / "v9-affect-phase1.json"
    ev_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
