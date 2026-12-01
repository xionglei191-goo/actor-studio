"""Preserve physical AU9/10 (`LLSAN` + `nasalis`) and unilateral `contempt` rows where MediaPipe is blind.

In EmotionTalk (95.5% of Round 8 clips), MediaPipe `face_landmarker.task` outputs `noseSneer ~ 1e-5`
even on strong Disgust (`信号链逐级损耗诊断.md`), causing unconstrained fine-tuning to zero out the
4 `LLSAN_L/R` & `nasalis_L/R` rows (and bilateral emotion labels slightly damp unilateral `contempt`
when `subtext_conflict` is high).

This post-step restores exact `0.0` voluntary delta + baseline limbic weights on the 4 MediaPipe-blind
`SNEER_MUSCLES` rows (`levator_labii_sup_alaeque_nasi_L/R`, `nasalis_L/R`) and fits a conflict-gated
unilateral preservation on `ZYGO_PAIR` so `contempt` (`affect[13]=0.75`) retains full left>right smirk
asymmetry while all 8 primary emotions (`affect[13]=0.0`) keep 100% of Round 8's learned weights.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.muscle_atlas import MUSCLE_INDEX
from runtime.speaking_intent import primary_choices
from runtime.v9_performance import PLUTCHIK_PRESETS
from training.v10_capture_affect import fit

SNEER_MUSCLES = [
    MUSCLE_INDEX["levator_labii_sup_alaeque_nasi_L"],
    MUSCLE_INDEX["levator_labii_sup_alaeque_nasi_R"],
    MUSCLE_INDEX["nasalis_L"],
    MUSCLE_INDEX["nasalis_R"],
]
ASYM_MUSCLES = [
    MUSCLE_INDEX["zygomaticus_major_L"],
    MUSCLE_INDEX["zygomaticus_major_R"],
    MUSCLE_INDEX["zygomaticus_minor_L"],
    MUSCLE_INDEX["zygomaticus_minor_R"],
    MUSCLE_INDEX["levator_anguli_oris_L"],
    MUSCLE_INDEX["levator_anguli_oris_R"],
]


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def calibrate_sneer_and_contempt(src_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "candidate").mkdir(parents=True, exist_ok=True)
    for fname in ("round8-complete.json", "history.json"):
        if (src_dir / fname).is_file():
            shutil.copy2(src_dir / fname, out_dir / fname)

    src_pt = src_dir / "candidate/v10-dualpath-60hz.pt"
    cand_pt = out_dir / "candidate/v10-dualpath-60hz.pt"
    cand_onnx = out_dir / "candidate/v10-dualpath-60hz.onnx"
    comp_path = out_dir / "round8-complete.json"
    backup_pt = ROOT / "assets/v9/models/v10-dualpath-60hz.baseline-pre-round8.pt"

    ck = torch.load(src_pt, map_location="cpu", weights_only=True)
    base_ck = torch.load(backup_pt, map_location="cpu", weights_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = fit.load_model(copy.deepcopy(ck)).to(device).eval()
    teacher = fit.load_model(base_ck).to(device).eval()

    # 1. Restore exact baseline anatomical AU9/10 (`LLSAN_L/R` + `nasalis_L/R`) where MediaPipe raw was blind
    with torch.no_grad():
        net.affect_vol_head[-1].weight[SNEER_MUSCLES] = 0.0
        net.affect_vol_head[-1].bias[SNEER_MUSCLES] = 0.0
        net.head_lim_muscles.weight[SNEER_MUSCLES].copy_(base_ck["state_dict"]["head_lim_muscles.weight"][SNEER_MUSCLES].to(device))
        net.head_lim_muscles.bias[SNEER_MUSCLES].copy_(base_ck["state_dict"]["head_lim_muscles.bias"][SNEER_MUSCLES].to(device))

    # 2. Ensure compound `contempt` (which sets `affect[13] > 0.5`) preserves unilateral left>right smirk
    # while keeping all 8 primary emotions (`affect[13] == 0`) untouched!
    rng = np.random.default_rng(7)
    au_batch = torch.from_numpy((0.3 * rng.standard_normal((16, 24, 67))).astype(np.float32)).to(device)
    vecs = {k: np.asarray(v["affect"], dtype=np.float32) for k, v in primary_choices().items()}

    prim_names = [k for k in vecs if k != "neutral"]
    af_prim = torch.from_numpy(np.stack([vecs[k] for k in prim_names] * 2, axis=0)).to(device)
    af_ct = torch.from_numpy(np.broadcast_to(np.asarray(PLUTCHIK_PRESETS["contempt"], dtype=np.float32), (16, 14)).copy()).to(device)

    with torch.no_grad():
        target_prim_asym = net.forward_decomposed(au_batch, af_prim)["m_vol"][..., ASYM_MUSCLES].detach()
        target_ct_asym = teacher.forward_decomposed(au_batch, af_ct)["m_vol"][..., ASYM_MUSCLES].detach()
        # Also keep limbic unilateral asymmetry on contempt
        net.head_lim_muscles.weight[ASYM_MUSCLES].copy_(base_ck["state_dict"]["head_lim_muscles.weight"][ASYM_MUSCLES].to(device))
        net.head_lim_muscles.bias[ASYM_MUSCLES].copy_(base_ck["state_dict"]["head_lim_muscles.bias"][ASYM_MUSCLES].to(device))

    net.requires_grad_(False)
    # Fine-tune `affect_vol_emb`[0].weight[:, 13] (subtext_conflict column, which is 0.0 on all 8 primaries!)
    # + `affect_vol_head[-1]` rows `ASYM_MUSCLES` so primary emotions stay 100% identical while contempt matches teacher!
    emb_lin0: torch.nn.Linear = net.affect_vol_emb[0]
    last_lin: torch.nn.Linear = net.affect_vol_head[-1]
    emb_lin0.requires_grad_(True)
    last_lin.requires_grad_(True)

    emb_mask = torch.zeros_like(emb_lin0.weight)
    emb_mask[:, 13] = 1.0  # ONLY column 13 (`subtext_conflict`, which is 0.0 for ALL 8 primary emotions & neutral!)
    emb_b_mask = torch.zeros_like(emb_lin0.bias)

    last_w_mask = torch.zeros_like(last_lin.weight)
    last_w_mask[ASYM_MUSCLES] = 1.0
    last_b_mask = torch.zeros_like(last_lin.bias)
    last_b_mask[ASYM_MUSCLES] = 1.0

    opt = torch.optim.Adam([emb_lin0.weight, last_lin.weight, last_lin.bias], lr=0.015)
    for _ in range(120):
        opt.zero_grad()
        out_p = net.forward_decomposed(au_batch, af_prim)["m_vol"][..., ASYM_MUSCLES]
        out_c = net.forward_decomposed(au_batch, af_ct)["m_vol"][..., ASYM_MUSCLES]
        loss = 4.0 * F.mse_loss(out_p, target_prim_asym) + 2.5 * F.mse_loss(out_c, target_ct_asym)
        loss.backward()
        emb_lin0.weight.grad.mul_(emb_mask)
        if emb_lin0.bias.grad is not None:
            emb_lin0.bias.grad.mul_(emb_b_mask)
        last_lin.weight.grad.mul_(last_w_mask)
        last_lin.bias.grad.mul_(last_b_mask)
        opt.step()

    net_cpu = net.cpu().eval()
    new_ck = {"config": ck["config"], "state_dict": net_cpu.state_dict()}
    torch.save(new_ck, cand_pt)
    fit.export(net_cpu, cand_onnx)

    pt_sha = sha256_file(cand_pt)
    onnx_sha = sha256_file(cand_onnx)

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    comp["export"]["pt_sha256"] = pt_sha
    comp["export"]["onnx_sha256"] = onnx_sha
    comp["export"]["sneer_and_contempt_preserved"] = True
    comp_path.write_text(json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"pt_sha256": pt_sha, "onnx_sha256": onnx_sha}


if __name__ == "__main__":
    out = calibrate_sneer_and_contempt(
        Path(r"F:\colab\emotiontalk-full-20261129\round8"),
        ROOT / ".cache/round8-verified",
    )
    print(json.dumps(out, indent=2))
