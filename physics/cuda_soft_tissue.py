"""Phase 2B: Batched PyTorch-CUDA Continuum Soft-Tissue Mechanics Solver (v9).

Pure PyTorch (CUDA/CPU) hyperelastic + active-muscle + biphasic-TMJ + sliding-contact solver
designed to run identically on:
  - Local Windows RTX 4070 (12 GB) with 12K-15K layered tetrahedra (rapid prototyping & FACS check)
  - Cloud Linux Colab A100 (40/80 GB) with 80K+ layered tetrahedra (200K+ viscoelastic dataset generation)

Constitutive physics (consistent mm / kPa / mm^3 -> uJ energy, mN force):
  1. Stable Neo-Hookean (Smith et al. 2018): inversion-safe, exact rest equilibrium, volume-conserving.
  2. Anisotropic Dermal Langer's Lines Collagen Tension: stiffens extension along Langer's lines while
     permitting natural compressive buckling (wrinkles) perpendicular to Langer's lines.
  3. Active 43-Muscle Volumetric Fiber Stress (top-K sparse packed per tet): self-limiting force-length
     contraction along curved anatomical fiber fields W_{e,k}, f_{0,e,k}.
  4. Biphasic TMJ Rigid Mandible + Cranium Periosteal Anchors (full ±62 mm jaw arch, zero vertical cuts).
  5. Frictionless Anatomical Sliding Contact: bilateral eyeball spheres, upper/lower dental arch points,
     and bilateral upper-vs-lower lip fissure contact barrier.
  6. Optional Kelvin-Voigt Viscoelastic Inertia for dynamic time-series sequences.
  7. Exact 2D Langer-aligned Surface Green-Lagrange Strain Tensor (E_par, E_perp, E_shear) per outer vertex.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from physics.muscle_atlas import MUSCLE_COUNT, MUSCLES, TMJ_HINGE_MM


@dataclass
class SolverConfig:
    bone_stiffness_kpa_mm: float = 160.0     # periosteal anchor stiffness (mN/mm)
    contact_stiffness: float = 120.0         # eye/teeth/lip contact penalty (mN/mm)
    muscle_force_scale: float = 2.65         # physiological active stress calibration
    langer_scale: float = 1.0
    max_iters: int = 260
    grad_tol: float = 0.08                   # mN RMS nodal residual convergence tolerance
    top_k_muscles: int = 8                   # max active overlapping muscles stored per tet
    tissue_density_g_cm3: float = 1.06       # human facial soft-tissue density (~1.06 g/cm^3)
    visco_damping: float = 14.0              # Kelvin-Voigt velocity damping (1/s)


def tmj_rigid_transform_torch(tmj_pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable batched biphasic TMJ rigid kinematics in PyTorch.

    Args:
        tmj_pose: (B, 3) [theta_open_rad, protrude_mm, lateral_mm]
    Returns:
        R: (B, 3, 3) rotation matrices
        t: (B, 3) translations such that p_posed = p_rest @ R^T + t
    """
    device, dtype = tmj_pose.device, tmj_pose.dtype
    B = tmj_pose.shape[0]
    theta = torch.clamp(tmj_pose[:, 0], -0.05, 0.52)
    protrude = torch.clamp(tmj_pose[:, 1], -3.0, 6.0)
    lateral = torch.clamp(tmj_pose[:, 2], -6.0, 6.0)

    c, s = torch.cos(theta), torch.sin(theta)
    zeros = torch.zeros(B, device=device, dtype=dtype)
    ones = torch.ones(B, device=device, dtype=dtype)
    R_open = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, c, -s], dim=-1),
            torch.stack([zeros, s, c], dim=-1),
        ],
        dim=-2,
    )

    yaw = torch.clamp(lateral / 95.0, -0.10, 0.10)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    R_yaw = torch.stack(
        [
            torch.stack([cy, zeros, sy], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-sy, zeros, cy], dim=-1),
        ],
        dim=-2,
    )
    R = torch.bmm(R_yaw, R_open)

    # Biphasic condylar glide along articular eminence past ~8 deg
    u = torch.clamp((theta - 0.14) / (0.45 - 0.14), 0.0, 1.0)
    glide = u * u * (3.0 - 2.0 * u)
    shift = torch.stack([lateral, -3.8 * glide, 7.5 * glide + protrude], dim=-1)
    pivot = torch.tensor(TMJ_HINGE_MM, device=device, dtype=dtype).view(1, 3)
    t = pivot + shift - torch.einsum("bij,j->bi", R, pivot[0])
    return R, t


def _cofactor_3x3(F: torch.Tensor) -> torch.Tensor:
    """Exact analytical cofactor matrix cof(F) = d(det F)/dF for shape (..., 3, 3)."""
    c0 = torch.cross(F[..., :, 1], F[..., :, 2], dim=-1)
    c1 = torch.cross(F[..., :, 2], F[..., :, 0], dim=-1)
    c2 = torch.cross(F[..., :, 0], F[..., :, 1], dim=-1)
    return torch.stack([c0, c1, c2], dim=-1)


class CudaSoftTissueSolver:
    """Batched GPU Continuum Soft-Tissue Mechanics Solver."""

    def __init__(
        self,
        anatomy_npz: Path | str | dict[str, np.ndarray],
        config: SolverConfig | None = None,
        device: str | torch.device | None = None,
    ):
        self.cfg = config or SolverConfig()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.dtype = torch.float32

        if isinstance(anatomy_npz, dict):
            data = anatomy_npz
        else:
            data = dict(np.load(str(anatomy_npz), allow_pickle=False))

        self.n_surf = int(data["n_surf"])
        self.n_layers = int(data["n_layers"])
        verts_np = data["verts_rest"].astype(np.float32)
        tets_np = data["tets"].astype(np.int64)
        self.n_nodes = len(verts_np)
        self.n_tets = len(tets_np)

        self.X_rest = torch.tensor(verts_np, device=self.device, dtype=self.dtype)
        self.tets = torch.tensor(tets_np, device=self.device, dtype=torch.long)
        self.surf_tris = torch.tensor(data["surf_tris"].astype(np.int64), device=self.device, dtype=torch.long)
        self.surf_nrm_rest = torch.tensor(data["surf_nrm_rest"].astype(np.float32), device=self.device, dtype=self.dtype)
        self.lip_pairs = torch.tensor(data["lip_pairs"].astype(np.int64), device=self.device, dtype=torch.long)

        # Precompute rest shape inverse B_e = D_m^{-1} and volumes V_e in float64 for accuracy
        X64 = torch.tensor(verts_np, device=self.device, dtype=torch.float64)
        x0 = X64[self.tets[:, 0]]
        Dm = torch.stack([X64[self.tets[:, 1]] - x0, X64[self.tets[:, 2]] - x0, X64[self.tets[:, 3]] - x0], dim=-1)
        det_Dm = torch.linalg.det(Dm)
        if float(det_Dm.min()) <= 0.0:
            raise ValueError(f"Non-positive rest tet determinant: min={float(det_Dm.min())}")
        self.vol_rest = (det_Dm / 6.0).to(self.dtype)               # (T,) mm^3
        self.Bm = torch.linalg.inv(Dm).to(self.dtype)               # (T, 3, 3)
        self.Bm_T = self.Bm.transpose(-1, -2).contiguous()          # (T, 3, 3)

        # Lumped nodal masses (grams -> mN*s^2/mm: 1 g = 1 mN * s^2 / m = 1e-3 mN * s^2 / mm)
        # Wait: F [mN] = m [kg] * a [mm/s^2] => 1 mm^3 of tissue (1.06e-6 kg) * 1 mm/s^2 = 1.06e-9 N = 1.06e-6 mN!
        tet_mass = self.vol_rest * (self.cfg.tissue_density_g_cm3 * 1e-6)  # mN * s^2 / mm
        nodal_mass = torch.zeros(self.n_nodes, device=self.device, dtype=self.dtype)
        for k in range(4):
            nodal_mass.index_add_(0, self.tets[:, k], 0.25 * tet_mass)
        self.nodal_mass = torch.clamp(nodal_mass, min=1e-7)

        # Material constants (kPa)
        self.mu = torch.tensor(data["tet_mu"], device=self.device, dtype=self.dtype)
        self.lam = torch.tensor(data["tet_lam"], device=self.device, dtype=self.dtype)
        self.langer_k = torch.tensor(data["tet_langer_k"], device=self.device, dtype=self.dtype) * self.cfg.langer_scale
        self.langer_dir = torch.tensor(data["tet_langer_dir"], device=self.device, dtype=self.dtype)

        # Pack top-K sparse active muscles per tetrahedron for fast GPU stress evaluation
        W_np = data["muscle_W"].astype(np.float32)       # (T, 43)
        F_np = data["muscle_F"].astype(np.float32)       # (T, 43, 3)
        K = min(self.cfg.top_k_muscles, MUSCLE_COUNT)
        top_idx = np.argpartition(-W_np, K - 1, axis=1)[:, :K]
        rows = np.arange(self.n_tets)[:, None]
        top_w = W_np[rows, top_idx]
        top_f = F_np[rows, top_idx]
        # Zero tiny weights < 0.008
        top_w = np.where(top_w > 0.008, top_w, 0.0).astype(np.float32)
        stress_arr = np.array([m.max_stress_kpa for m in MUSCLES], dtype=np.float32) * self.cfg.muscle_force_scale
        stretch_arr = np.array([m.target_stretch for m in MUSCLES], dtype=np.float32)
        self.m_idx = torch.tensor(top_idx, device=self.device, dtype=torch.long)            # (T, K)
        self.m_w_stress = torch.tensor(top_w * stress_arr[top_idx], device=self.device, dtype=self.dtype)  # (T, K)
        self.m_target = torch.tensor(stretch_arr[top_idx], device=self.device, dtype=self.dtype)           # (T, K)
        self.m_f0 = torch.tensor(top_f, device=self.device, dtype=self.dtype)                              # (T, K, 3)

        # Bone anchors
        self.w_skull = torch.tensor(data["w_skull"], device=self.device, dtype=self.dtype)
        self.w_mandible = torch.tensor(data["w_mandible"], device=self.device, dtype=self.dtype)

        # Smooth kinematic mandible blend (harmonic diffusion from bone anchors for fast warm-starting)
        self.mand_warm_blend = self._compute_harmonic_mandible_blend(verts_np, tets_np, data["w_skull"], data["w_mandible"])

        # Colliders: Eyeballs + Upper/Lower Teeth
        self.eye_centers = torch.tensor(data["eye_centers"], device=self.device, dtype=self.dtype)  # (2, 3)
        self.eye_radius = float(data["eye_radius_mm"]) + 0.55
        self.upper_teeth = torch.tensor(data["upper_teeth_pts"], device=self.device, dtype=self.dtype)
        self.lower_teeth = torch.tensor(data["lower_teeth_pts"], device=self.device, dtype=self.dtype)

        # Restrict teeth collision check to oral & cheek nodes for speed
        oral_mask = (
            (self.X_rest[:, 0].abs() < 46.0)
            & (self.X_rest[:, 1] > -96.0)
            & (self.X_rest[:, 1] < -38.0)
            & (self.X_rest[:, 2] > -12.0)
        )
        self.oral_node_idx = torch.where(oral_mask)[0]
        # Periorbital nodes for globe collision
        eye_mask = (
            (self.X_rest[:, 0].abs() > 10.0)
            & (self.X_rest[:, 0].abs() < 52.0)
            & (self.X_rest[:, 1] > -22.0)
            & (self.X_rest[:, 1] < 24.0)
            & (self.X_rest[:, 2] > -6.0)
        )
        self.eye_node_idx = torch.where(eye_mask)[0]

        # Rest-clearance clamping so ZERO artificial contact forces exist in neutral rest!
        x_eye_rest = self.X_rest[self.eye_node_idx]
        self.eye_r_safe = []
        for s_idx in range(2):
            d_rest_eye = torch.norm(x_eye_rest - self.eye_centers[s_idx].view(1, 3), dim=-1)
            self.eye_r_safe.append(torch.minimum(torch.full_like(d_rest_eye, self.eye_radius), d_rest_eye - 1e-3))

        teeth_rest_all = torch.cat([self.upper_teeth, self.lower_teeth], dim=0)
        d_rest_teeth = torch.cdist(self.X_rest[self.oral_node_idx], teeth_rest_all).min(dim=-1).values
        self.tooth_r_safe = torch.minimum(torch.full_like(d_rest_teeth, 3.0), d_rest_teeth - 1e-3)

        self.lip_gap_safe = []
        if len(self.lip_pairs) > 0:
            u_idx = self.lip_pairs[:, 0]
            l_idx = self.lip_pairs[:, 1]
            for lyr in range(self.n_layers + 1):
                off = lyr * self.n_surf
                rest_gap = self.X_rest[u_idx + off, 1] - self.X_rest[l_idx + off, 1]
                self.lip_gap_safe.append(torch.minimum(torch.full_like(rest_gap, 0.45), rest_gap - 1e-3))

        # Precompute 2D Langer-aligned surface tangent frames & tributary surface areas
        self._precompute_surface_strain_frames(data["surf_tris"], verts_np[: self.n_surf], data["surf_nrm_rest"])

        # Resolution-invariant area-weighted bone anchor weights (identical physical Robin stiffness on 12K & 70K!)
        node_area = self.surf_vert_area.repeat(self.n_layers + 1)
        area_scale = node_area / 20.0  # normalized so 12K average node (~20 mm^2) keeps scale ~1.0
        self.w_skull_eff = self.w_skull * area_scale
        self.w_mandible_eff = self.w_mandible * area_scale

        # Precompute Jacobi diagonal stiffness preconditioner K_diag (N,)
        self.K_diag = self._precompute_jacobi_diag()

        # Keep v8 skin binding on CPU numpy for fast optional high-res skin warping
        self.binding = {
            "bind_v8_idx": data["bind_v8_idx"],
            "bind_tri_vid": data["bind_tri_vid"],
            "bind_bary": data["bind_bary"],
            "bind_blend": data["bind_blend"],
            "lower_oral_idx": data["lower_oral_idx"] if "lower_oral_idx" in data else np.zeros(0, dtype=np.int32),
        }

    def _compute_harmonic_mandible_blend(
        self,
        verts: np.ndarray,
        tets: np.ndarray,
        w_skull: np.ndarray,
        w_mand: np.ndarray,
    ) -> torch.Tensor:
        """Exact sparse linear harmonic mandible field (L + diag(ws + wm)) beta = wm (resolution-independent!)."""
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        n = len(verts)
        edges = np.vstack(
            [
                tets[:, [0, 1]],
                tets[:, [0, 2]],
                tets[:, [0, 3]],
                tets[:, [1, 2]],
                tets[:, [1, 3]],
                tets[:, [2, 3]],
            ]
        )
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        i, j = edges[:, 0], edges[:, 1]
        # Inverse edge-length cotangent-like harmonic weights (scale invariant across 12K and 80K!)
        elen = np.maximum(np.linalg.norm(verts[i] - verts[j], axis=1), 0.5)
        w_e = 1.0 / elen
        rows = np.concatenate([i, j, i, j])
        cols = np.concatenate([j, i, i, j])
        vals = np.concatenate([-w_e, -w_e, w_e, w_e])
        L = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()

        # Scale Dirichlet weights consistently with average nodal Laplacian diagonal
        mean_diag = float(np.mean(L.diagonal()))
        ws = w_skull.astype(np.float64) * (mean_diag * 1.2)
        wm = w_mand.astype(np.float64) * (mean_diag * 1.2)
        A = L + sparse.diags(ws + wm + 1e-8, format="csc")
        beta = np.clip(spsolve(A, wm), 0.0, 1.0)
        return torch.tensor(beta.astype(np.float32), device=self.device, dtype=self.dtype)

    def _precompute_jacobi_diag(self) -> torch.Tensor:
        """Approximate diagonal nodal Hessian K_ii from rest elastic Lamé moduli + bone anchors."""
        # Shape-function gradient vectors g_1, g_2, g_3 are rows of B_m, g_0 = -(g_1+g_2+g_3)
        g1, g2, g3 = self.Bm[:, 0, :], self.Bm[:, 1, :], self.Bm[:, 2, :]
        g0 = -(g1 + g2 + g3)
        gs = (g0, g1, g2, g3)
        stiff = self.vol_rest * (2.0 * self.mu + self.lam + 0.5 * self.langer_k)
        K_diag = torch.zeros(self.n_nodes, device=self.device, dtype=self.dtype)
        for k in range(4):
            norm2 = (gs[k] * gs[k]).sum(dim=-1)
            K_diag.index_add_(0, self.tets[:, k], stiff * norm2)
        K_diag = K_diag + self.cfg.bone_stiffness_kpa_mm * (self.w_skull_eff + self.w_mandible_eff)
        return torch.clamp(K_diag, min=1.0)

    def _precompute_surface_strain_frames(
        self,
        surf_tris: np.ndarray,
        surf_verts: np.ndarray,
        surf_nrm: np.ndarray,
    ):
        """Build orthonormal Langer-aligned 2D rest reference frames on every outer dermal triangle."""
        from physics.muscle_atlas import langer_direction_field

        v0 = surf_verts[surf_tris[:, 0]]
        v1 = surf_verts[surf_tris[:, 1]]
        v2 = surf_verts[surf_tris[:, 2]]
        cen = (v0 + v1 + v2) / 3.0
        fn = np.cross(v1 - v0, v2 - v0)
        area = 0.5 * np.linalg.norm(fn, axis=1)
        fn = fn / np.maximum(2.0 * area[:, None], 1e-8)

        # Project Langer direction into triangle plane -> e1 (along Langer), e2 = fn x e1 (wrinkle axis!)
        l_dir = langer_direction_field(cen)
        e1 = l_dir - np.sum(l_dir * fn, axis=1, keepdims=True) * fn
        e1_norm = np.linalg.norm(e1, axis=1, keepdims=True)
        # Fallback if Langer was near-normal
        fallback = v1 - v0
        fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-8)
        e1 = np.where(e1_norm > 1e-4, e1 / np.maximum(e1_norm, 1e-8), fallback)
        e2 = np.cross(fn, e1)
        e2 /= np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-8)

        # 2D rest triangle coordinates D2 = [[(v1-v0).e1, (v2-v0).e1], [(v1-v0).e2, (v2-v0).e2]]
        d1 = v1 - v0
        d2 = v2 - v0
        D2 = np.zeros((len(surf_tris), 2, 2), dtype=np.float64)
        D2[:, 0, 0] = np.sum(d1 * e1, axis=1)
        D2[:, 1, 0] = np.sum(d1 * e2, axis=1)
        D2[:, 0, 1] = np.sum(d2 * e1, axis=1)
        D2[:, 1, 1] = np.sum(d2 * e2, axis=1)
        det2 = D2[:, 0, 0] * D2[:, 1, 1] - D2[:, 0, 1] * D2[:, 1, 0]
        inv_D2 = np.zeros_like(D2)
        safe = np.abs(det2) > 1e-8
        inv_D2[safe, 0, 0] = D2[safe, 1, 1] / det2[safe]
        inv_D2[safe, 0, 1] = -D2[safe, 0, 1] / det2[safe]
        inv_D2[safe, 1, 0] = -D2[safe, 1, 0] / det2[safe]
        inv_D2[safe, 1, 1] = D2[safe, 0, 0] / det2[safe]

        self.surf_inv_D2 = torch.tensor(inv_D2.astype(np.float32), device=self.device, dtype=self.dtype)
        self.surf_area = torch.tensor(area.astype(np.float32), device=self.device, dtype=self.dtype)
        vert_area = np.zeros(self.n_surf, dtype=np.float32)
        for k in range(3):
            np.add.at(vert_area, surf_tris[:, k], area.astype(np.float32) / 3.0)
        self.surf_vert_area = torch.tensor(np.maximum(vert_area, 1e-6), device=self.device, dtype=self.dtype)

    def energy_and_grad(
        self,
        x: torch.Tensor,
        muscles: torch.Tensor,
        mand_targets: torch.Tensor,
        teeth_all: torch.Tensor,
        x_inertia_pred: torch.Tensor | None = None,
        x_prev: torch.Tensor | None = None,
        dt: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate total batched potential energy E (B,), exact analytical gradient g (B, N, 3), and min det(F) (B,)."""
        B = x.shape[0]
        t0, t1, t2, t3 = self.tets[:, 0], self.tets[:, 1], self.tets[:, 2], self.tets[:, 3]

        # 1. Deformation gradient F = Ds @ Bm, shape (B, T, 3, 3)
        x0 = x[:, t0]
        Ds = torch.stack([x[:, t1] - x0, x[:, t2] - x0, x[:, t3] - x0], dim=-1)
        F = torch.matmul(Ds, self.Bm.unsqueeze(0))

        # 2. Stable Neo-Hookean energy + first Piola-Kirchhoff stress P_snh
        Ic = (F * F).sum(dim=(-1, -2))                      # (B, T)
        cofF = _cofactor_3x3(F)                             # (B, T, 3, 3)
        J = (F[..., :, 0] * cofF[..., :, 0]).sum(dim=-1)    # (B, T)
        mu = self.mu.unsqueeze(0)
        lam = self.lam.unsqueeze(0)
        Jm1 = J - 1.0
        psi = 0.5 * mu * (Ic - 3.0) - mu * Jm1 + 0.5 * lam * (Jm1 * Jm1)
        # Smooth volumetric anti-crush barrier below J < 0.28: zero for healthy tets, gently inflates
        # heavily compressed lip/corner tets without ever deadlocking the line search!
        j_crush = torch.clamp(0.28 - J, min=0.0)
        psi = psi + 1.5 * lam * (j_crush * j_crush)
        p_j_coeff = lam * Jm1 - mu - 3.0 * lam * j_crush
        P = mu.unsqueeze(-1).unsqueeze(-1) * F + p_j_coeff.unsqueeze(-1).unsqueeze(-1) * cofF

        # 3. Anisotropic Dermal Langer's Lines tension (resists extension only; allows perpendicular wrinkle buckling)
        l_vec = torch.einsum("btij,tj->bti", F, self.langer_dir)           # (B, T, 3)
        l_len = torch.sqrt((l_vec * l_vec).sum(dim=-1) + 1e-8)             # (B, T)
        l_ext = torch.clamp(l_len - 1.0, min=0.0)
        lk = self.langer_k.unsqueeze(0)
        psi = psi + 0.5 * lk * (l_ext * l_ext)
        l_scale = (lk * l_ext / l_len).unsqueeze(-1).unsqueeze(-1)
        P = P + l_scale * torch.einsum("bti,tj->btij", l_vec, self.langer_dir)

        # 4. Active 43-Muscle Volumetric Contraction Stress (packed top-K muscles per tet)
        # Gather activations a_{b, m_idx[t, k]} -> (B, T, K)
        a_tk = muscles[:, self.m_idx]                                      # (B, T, K)
        w_eff = a_tk * self.m_w_stress.unsqueeze(0)                        # (B, T, K)
        # f_vec = F @ f0 -> (B, T, K, 3)
        f_vec = torch.einsum("btij,tkj->btki", F, self.m_f0)
        f_len = torch.sqrt((f_vec * f_vec).sum(dim=-1) + 1e-8)             # (B, T, K)
        f_diff = f_len - self.m_target.unsqueeze(0)
        psi = psi + 0.5 * (w_eff * f_diff * f_diff).sum(dim=-1)
        m_coeff = w_eff * f_diff / f_len                                   # (B, T, K)
        P = P + torch.einsum("btk,btki,tkj->btij", m_coeff, f_vec, self.m_f0)

        # Integrate tet energy and scatter nodal elastic+muscle gradients
        vol = self.vol_rest.unsqueeze(0)                                   # (1, T)
        E_total = (psi * vol).sum(dim=-1)                                  # (B,)
        H = (vol.unsqueeze(-1).unsqueeze(-1) * torch.matmul(P, self.Bm_T.unsqueeze(0)))  # (B, T, 3, 3)
        g1, g2, g3 = H[..., :, 0], H[..., :, 1], H[..., :, 2]
        g0 = -(g1 + g2 + g3)

        grad = torch.zeros_like(x)
        grad.index_add_(1, t0, g0)
        grad.index_add_(1, t1, g1)
        grad.index_add_(1, t2, g2)
        grad.index_add_(1, t3, g3)

        # 5. Cranium & Biphasic TMJ Mandible Bone Anchors (area-weighted -> resolution-invariant!)
        kb = self.cfg.bone_stiffness_kpa_mm
        diff_skull = x - self.X_rest.unsqueeze(0)
        ws = (kb * self.w_skull_eff).view(1, self.n_nodes, 1)
        E_total = E_total + 0.5 * (ws.squeeze(-1) * (diff_skull * diff_skull).sum(dim=-1)).sum(dim=-1)
        grad = grad + ws * diff_skull

        diff_mand = x - mand_targets
        wm = (kb * self.w_mandible_eff).view(1, self.n_nodes, 1)
        E_total = E_total + 0.5 * (wm.squeeze(-1) * (diff_mand * diff_mand).sum(dim=-1)).sum(dim=-1)
        grad = grad + wm * diff_mand

        # 6. Bilateral Eyeball Frictionless Sliding Contact (rest-clearance clamped -> zero rest force)
        kc = self.cfg.contact_stiffness
        x_eye = x[:, self.eye_node_idx]                                    # (B, Ne, 3)
        for s_idx in range(2):
            ec = self.eye_centers[s_idx].view(1, 1, 3)
            rel = x_eye - ec
            dist = torch.sqrt((rel * rel).sum(dim=-1) + 1e-8)
            pen = torch.clamp(self.eye_r_safe[s_idx].unsqueeze(0) - dist, min=0.0)
            E_total = E_total + 0.5 * kc * (pen * pen).sum(dim=-1)
            push = (-kc * pen / dist).unsqueeze(-1) * rel
            grad.index_add_(1, self.eye_node_idx, push)

        # 7. Upper & Lower Dental Arch Sliding Contact (lips/cheeks glide over teeth without clipping)
        x_oral = x[:, self.oral_node_idx]                                  # (B, No, 3)
        d_mat = torch.cdist(x_oral, teeth_all)                             # (B, No, N_teeth)
        min_d, min_i = d_mat.min(dim=-1)                                   # (B, No)
        pen_t = torch.clamp(self.tooth_r_safe.unsqueeze(0) - min_d, min=0.0)
        if float(pen_t.detach().max()) > 0.0:
            nearest_tooth = torch.gather(teeth_all, 1, min_i.unsqueeze(-1).expand(-1, -1, 3))
            rel_t = x_oral - nearest_tooth
            dist_t = torch.sqrt((rel_t * rel_t).sum(dim=-1) + 1e-8)
            E_total = E_total + 0.5 * (0.75 * kc) * (pen_t * pen_t).sum(dim=-1)
            push_t = (-(0.75 * kc) * pen_t / dist_t).unsqueeze(-1) * rel_t
            grad.index_add_(1, self.oral_node_idx, push_t)

        # 8. Bilateral Upper/Lower Lip Fissure Contact (prevents lips passing through each other on closure!)
        if len(self.lip_pairs) > 0:
            u_idx = self.lip_pairs[:, 0]
            l_idx = self.lip_pairs[:, 1]
            for lyr in range(self.n_layers + 1):
                off = lyr * self.n_surf
                ui = u_idx + off
                li = l_idx + off
                gap_y = x[:, ui, 1] - x[:, li, 1]
                pen_lip = torch.clamp(self.lip_gap_safe[lyr].unsqueeze(0) - gap_y, min=0.0)
                E_total = E_total + 0.5 * (1.2 * kc) * (pen_lip * pen_lip).sum(dim=-1)
                f_lip = -(1.2 * kc) * pen_lip
                g_u = torch.zeros((B, len(ui), 3), device=self.device, dtype=self.dtype)
                g_u[..., 1] = f_lip
                grad.index_add_(1, ui, g_u)
                grad.index_add_(1, li, -g_u)

        # 9. Optional Dynamic Kelvin-Voigt Viscoelastic Inertia
        if x_inertia_pred is not None and x_prev is not None and dt is not None:
            inv_dt2 = 1.0 / max(dt * dt, 1e-6)
            m_w = (self.nodal_mass * inv_dt2).view(1, self.n_nodes, 1)
            di = x - x_inertia_pred
            E_total = E_total + 0.5 * (m_w.squeeze(-1) * (di * di).sum(dim=-1)).sum(dim=-1)
            grad = grad + m_w * di

            damp_w = (self.nodal_mass * self.cfg.visco_damping / max(dt, 1e-4)).view(1, self.n_nodes, 1)
            dv = x - x_prev
            E_total = E_total + 0.5 * (damp_w.squeeze(-1) * (dv * dv).sum(dim=-1)).sum(dim=-1)
            grad = grad + damp_w * dv

        return E_total, grad, J.min(dim=-1).values

    @torch.no_grad()
    def _solve_stage(
        self,
        x_start: torch.Tensor,
        a: torch.Tensor,
        tmj: torch.Tensor,
        x_inertia_pred: torch.Tensor | None,
        x_prev: torch.Tensor | None,
        dt: float | None,
        iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Run Preconditioned Nesterov + Adaptive Restart for one continuation stage."""
        B = a.shape[0]
        R_m, t_m = tmj_rigid_transform_torch(tmj)
        mand_targets = torch.einsum("nj,bij->bni", self.X_rest, R_m) + t_m.unsqueeze(1)
        lower_teeth_posed = torch.einsum("nj,bij->bni", self.lower_teeth, R_m) + t_m.unsqueeze(1)
        upper_teeth_b = self.upper_teeth.unsqueeze(0).expand(B, -1, -1)
        teeth_all = torch.cat([upper_teeth_b, lower_teeth_posed], dim=1)

        K_diag = self.K_diag
        if dt is not None and x_inertia_pred is not None:
            K_diag = K_diag + self.nodal_mass * (1.0 / max(dt * dt, 1e-6) + self.cfg.visco_damping / max(dt, 1e-4))
        inv_K = (1.0 / K_diag).view(1, self.n_nodes, 1)

        x = x_start.clone()
        y = x.clone()
        step = torch.full((B, 1, 1), 0.42, device=self.device, dtype=self.dtype)
        t_nes = torch.ones((B, 1, 1), device=self.device, dtype=self.dtype)

        E_y, g_y, min_det = self.energy_and_grad(y, a, mand_targets, teeth_all, x_inertia_pred, x_prev, dt)
        E_prev_x = E_y.clone()
        used = 0

        for it in range(iters):
            used = it + 1
            grad_rms = torch.sqrt((g_y * g_y).mean(dim=(-1, -2)))
            if float(grad_rms.max()) < self.cfg.grad_tol:
                x = y
                break

            d = -inv_K * g_y
            # Cap per-node trial step magnitude to 2.2 mm so large TMJ increments NEVER leap across a tet face!
            d_norm = torch.sqrt((d * d).sum(dim=-1, keepdim=True) + 1e-12)
            d = d * torch.clamp(2.2 / d_norm, max=1.0)

            cand = y + step * d
            E_cand, g_cand, min_det_c = self.energy_and_grad(cand, a, mand_targets, teeth_all, x_inertia_pred, x_prev, dt)

            bad = (E_cand > E_y + 1e-3) | (min_det_c < 0.02) | torch.isnan(E_cand)
            if bad.any():
                for _ in range(6):
                    step = torch.where(bad.view(B, 1, 1), step * 0.45, step)
                    cand_try = y + step * d
                    E_try, g_try, md_try = self.energy_and_grad(
                        cand_try, a, mand_targets, teeth_all, x_inertia_pred, x_prev, dt
                    )
                    keep = (~bad) | ((E_try <= E_y + 1e-3) & (md_try >= 0.01) & (~torch.isnan(E_try)))
                    cand = torch.where(bad.view(B, 1, 1), cand_try, cand)
                    E_cand = torch.where(bad, E_try, E_cand)
                    g_cand = torch.where(bad.view(B, 1, 1), g_try, g_cand)
                    min_det_c = torch.where(bad, md_try, min_det_c)
                    bad = ~keep
                    if not bad.any():
                        break

            x_new = torch.where(bad.view(B, 1, 1), x, cand)
            E_new = torch.where(bad, E_prev_x, E_cand)

            dx = x_new - x
            oppose = ((y - x_new) * dx).sum(dim=(-1, -2)) > 0.0
            restart = oppose | (E_new > E_prev_x) | bad
            t_next = torch.where(
                restart.view(B, 1, 1),
                torch.ones_like(t_nes),
                0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t_nes * t_nes)),
            )
            beta_m = torch.where(restart.view(B, 1, 1), torch.zeros_like(t_nes), (t_nes - 1.0) / t_next)
            beta_m = torch.clamp(beta_m, 0.0, 0.88)

            y_cand = x_new + beta_m * dx
            # Guard momentum extrapolation against tet inversion: fall back to x_new where momentum flips a tet
            E_yc, g_yc, md_yc = self.energy_and_grad(y_cand, a, mand_targets, teeth_all, x_inertia_pred, x_prev, dt)
            flip_m = (md_yc < 0.04) | torch.isnan(E_yc)
            if flip_m.any():
                y = torch.where(flip_m.view(B, 1, 1), x_new, y_cand)
                E_xn, g_xn, md_xn = self.energy_and_grad(x_new, a, mand_targets, teeth_all, x_inertia_pred, x_prev, dt)
                E_y = torch.where(flip_m, E_xn, E_yc)
                g_y = torch.where(flip_m.view(B, 1, 1), g_xn, g_yc)
                min_det = torch.where(flip_m, md_xn, md_yc)
                t_nes = torch.where(flip_m.view(B, 1, 1), torch.ones_like(t_next), t_next)
            else:
                y, E_y, g_y, min_det = y_cand, E_yc, g_yc, md_yc
                t_nes = t_next

            x = x_new
            E_prev_x = E_new
            step = torch.clamp(torch.where(restart.view(B, 1, 1), step * 0.85, step * 1.08), 0.015, 0.90)

        E_fin, g_fin, min_det_fin = self.energy_and_grad(x, a, mand_targets, teeth_all, x_inertia_pred, x_prev, dt)
        return x, E_fin, g_fin, min_det_fin, used

    @torch.no_grad()
    def solve(
        self,
        muscles: torch.Tensor | np.ndarray,
        tmj_pose: torch.Tensor | np.ndarray | None = None,
        x_init: torch.Tensor | None = None,
        x_prev: torch.Tensor | None = None,
        x_prev2: torch.Tensor | None = None,
        dt: float | None = None,
        max_iters: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Solve batched equilibrium (or dynamic viscoelastic step) with inversion-free TMJ continuation."""
        a = torch.as_tensor(muscles, device=self.device, dtype=self.dtype)
        if a.ndim == 1:
            a = a.unsqueeze(0)
        B = a.shape[0]
        a = torch.clamp(a, 0.0, 1.0)

        if tmj_pose is None:
            tmj = torch.zeros((B, 3), device=self.device, dtype=self.dtype)
        else:
            tmj = torch.as_tensor(tmj_pose, device=self.device, dtype=self.dtype)
            if tmj.ndim == 1:
                tmj = tmj.unsqueeze(0).expand(B, -1)

        x_inertia_pred = (2.0 * x_prev - x_prev2) if (x_prev is not None and x_prev2 is not None and dt is not None) else None
        total_iters = max_iters or self.cfg.max_iters

        if x_init is not None:
            x, E_fin, g_fin, min_det_fin, used = self._solve_stage(
                x_init, a, tmj, x_inertia_pred, x_prev, dt, total_iters
            )
        else:
            # Start strictly from inversion-free rest state X_rest (min_det_F == 1.000)
            # and smoothly ramp large TMJ jaw openings across continuation stages with safe harmonic prediction!
            max_tmj_angle = float(tmj[:, 0].abs().max())
            if max_tmj_angle > 0.10:
                stages = (0.25, 0.50, 0.75, 1.00)
                stage_iters = (55, 55, 65, max(140, total_iters - 175))
            else:
                stages = (1.00,)
                stage_iters = (total_iters,)

            x = self.X_rest.unsqueeze(0).expand(B, -1, -1).clone()
            beta = self.mand_warm_blend.view(1, self.n_nodes, 1)
            prev_mand_disp = torch.zeros_like(x)
            used = 0
            t0, t1, t2, t3 = self.tets[:, 0], self.tets[:, 1], self.tets[:, 2], self.tets[:, 3]
            for frac, siters in zip(stages, stage_iters):
                # Smooth adaptive harmonic jaw warm-start increment (bisects scale if full jump compresses a tet)
                R_s, t_s = tmj_rigid_transform_torch(tmj * frac)
                mand_disp = (torch.einsum("nj,bij->bni", self.X_rest, R_s) + t_s.unsqueeze(1)) - self.X_rest.unsqueeze(0)
                delta_m = mand_disp - prev_mand_disp
                applied = torch.zeros(B, dtype=torch.bool, device=self.device)
                for scale in (1.0, 0.65, 0.35):
                    x_pred = x + (scale * beta) * delta_m
                    Ds_p = torch.stack(
                        [x_pred[:, t1] - x_pred[:, t0], x_pred[:, t2] - x_pred[:, t0], x_pred[:, t3] - x_pred[:, t0]],
                        dim=-1,
                    )
                    J_p = torch.linalg.det(torch.matmul(Ds_p, self.Bm.unsqueeze(0))).min(dim=-1).values
                    take = (~applied) & (J_p > 0.25)
                    if take.any():
                        x = torch.where(take.view(B, 1, 1), x_pred, x)
                        prev_mand_disp = torch.where(take.view(B, 1, 1), prev_mand_disp + scale * delta_m, prev_mand_disp)
                        applied = applied | take
                    if applied.all():
                        break

                x, E_fin, g_fin, min_det_fin, u_s = self._solve_stage(
                    x, a * frac, tmj * frac, x_inertia_pred, x_prev, dt, siters
                )
                used += u_s

        vol_ratio = self.compute_volume_ratio(x)
        strain_v = self.compute_surface_strain(x[:, : self.n_surf])

        return {
            "x": x,                                           # (B, N, 3) solved 3D positions
            "disp": x - self.X_rest.unsqueeze(0),             # (B, N, 3) displacements (mm)
            "surf_pos": x[:, : self.n_surf],                  # (B, N_surf, 3) outer dermal positions
            "surf_disp": x[:, : self.n_surf] - self.X_rest[: self.n_surf].unsqueeze(0),
            "surf_strain": strain_v,                          # (B, N_surf, 3) [E_par, E_perp, E_shear] in Langer frame
            "energy": E_fin,                                  # (B,)
            "grad_rms": torch.sqrt((g_fin * g_fin).mean(dim=(-1, -2))),
            "min_det_F": min_det_fin,                         # (B,) strictly > 0
            "vol_ratio": vol_ratio,                           # (B,) total_vol / rest_vol (~1.00)
            "iters_used": torch.tensor(used, device=self.device),
        }

    @torch.no_grad()
    def compute_volume_ratio(self, x: torch.Tensor) -> torch.Tensor:
        t0, t1, t2, t3 = self.tets[:, 0], self.tets[:, 1], self.tets[:, 2], self.tets[:, 3]
        x0 = x[:, t0]
        d1, d2, d3 = x[:, t1] - x0, x[:, t2] - x0, x[:, t3] - x0
        vol = (torch.cross(d1, d2, dim=-1) * d3).sum(dim=-1) / 6.0
        return vol.sum(dim=-1) / self.vol_rest.sum()

    @torch.no_grad()
    def compute_surface_strain(self, surf_x: torch.Tensor) -> torch.Tensor:
        """Compute exact 2D Green-Lagrange tangential strain (E_par, E_perp, E_shear) in Langer's Lines frame.

        - E_perp < 0: compression perpendicular to Langer's lines -> dynamic wrinkle formation!
        - E_par + E_perp > 0: areal skin stretch -> pore elongation & subtle blanching!
        """
        B = surf_x.shape[0]
        i0, i1, i2 = self.surf_tris[:, 0], self.surf_tris[:, 1], self.surf_tris[:, 2]
        v0 = surf_x[:, i0]
        d1 = surf_x[:, i1] - v0
        d2 = surf_x[:, i2] - v0
        Ds = torch.stack([d1, d2], dim=-1)                       # (B, F, 3, 2)
        F2 = torch.matmul(Ds, self.surf_inv_D2.unsqueeze(0))     # (B, F, 3, 2)
        C2 = torch.matmul(F2.transpose(-1, -2), F2)              # (B, F, 2, 2)
        E_par = 0.5 * (C2[..., 0, 0] - 1.0)
        E_perp = 0.5 * (C2[..., 1, 1] - 1.0)
        E_shr = 0.5 * C2[..., 0, 1]
        tri_strain = torch.stack([E_par, E_perp, E_shr], dim=-1)  # (B, F, 3)

        # Area-weighted scatter to surface vertices
        w_tri = (self.surf_area / 3.0).view(1, -1, 1) * tri_strain
        vert_strain = torch.zeros((B, self.n_surf, 3), device=self.device, dtype=self.dtype)
        vert_strain.index_add_(1, i0, w_tri)
        vert_strain.index_add_(1, i1, w_tri)
        vert_strain.index_add_(1, i2, w_tri)
        return vert_strain / self.surf_vert_area.view(1, self.n_surf, 1)

    def warp_v8_head_vertices(
        self,
        head_pos_rest: np.ndarray,
        surf_disp_np: np.ndarray,
        tmj_pose_np: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply solved outer dermal displacement (N_surf, 3) to all 225,668 v8 Head vertices cleanly."""
        from physics.muscle_atlas import tmj_rigid_transform

        out = head_pos_rest.astype(np.float32).copy()
        idx = self.binding["bind_v8_idx"]
        vids = self.binding["bind_tri_vid"]      # (M, 3)
        bary = self.binding["bind_bary"]         # (M, 3)
        blend = self.binding["bind_blend"]       # (M,)
        d_interp = (
            surf_disp_np[vids[:, 0]] * bary[:, 0:1]
            + surf_disp_np[vids[:, 1]] * bary[:, 1:2]
            + surf_disp_np[vids[:, 2]] * bary[:, 2:3]
        )
        out[idx] = out[idx] + d_interp * blend[:, None]

        # Deep lower oral cavity mucosa (outside facial UV0) follows the biphasic TMJ mandible smoothly
        lo_idx = self.binding.get("lower_oral_idx")
        if tmj_pose_np is not None and lo_idx is not None and len(lo_idx) > 0:
            R_m, t_m = tmj_rigid_transform(float(tmj_pose_np[0]), float(tmj_pose_np[1]), float(tmj_pose_np[2]))
            p_lo = head_pos_rest[lo_idx].astype(np.float64)
            out[lo_idx] = (p_lo @ R_m.T + t_m).astype(np.float32)
        return out
