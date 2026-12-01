"""Causal conditional variational motion decoders (flat Student and Nested Multi-Rate HierarchicalStudent)."""
import torch
from torch import nn
from torch.nn import functional as F

from runtime.features import AUDIO_DIM
from runtime.rig import OUTPUT_DIM
from runtime.semantics import DIM

STYLE = 12
TEACHER = 256


class Student(nn.Module):
    """Revision <= 2 flat 30 Hz causal motion decoder (kept 100% compatible for A/B/C checkpoints)."""

    def __init__(self, width=128):
        super().__init__()
        self.width = width
        self.text = nn.Sequential(nn.Linear(DIM, 64), nn.LayerNorm(64), nn.SiLU())
        self.prior = nn.Linear(64, STYLE * 2)
        self.posterior = nn.Sequential(nn.Linear(64 + OUTPUT_DIM * 2, 96), nn.SiLU(), nn.Linear(96, STYLE * 2))
        self.audio = nn.Sequential(nn.Linear(AUDIO_DIM, 80), nn.LayerNorm(80), nn.SiLU())
        self.core = nn.GRU(80 + 64 + STYLE, width, 2, batch_first=True)
        self.face = nn.Linear(width, 51)
        self.pose = nn.Linear(width, OUTPUT_DIM - 51)
        self.whitebox = nn.Linear(width, TEACHER)
        nn.init.constant_(self.face.bias, -2.6)
        nn.init.zeros_(self.pose.bias)

    def parameters_for_style(self, embedding, target=None, mask=None):
        text = self.text(embedding)
        prior = self.prior(text)
        if target is None:
            return text, prior, prior
        coverage = mask.sum(dim=1).clamp_min(1)
        mean = (target * mask).sum(dim=1) / coverage
        speed = ((target[:, 1:] - target[:, :-1]).abs() * mask[:, 1:] * mask[:, :-1]).sum(dim=1) / coverage
        return text, prior, self.posterior(torch.cat([text, mean, speed], dim=-1))

    def decode(self, audio, text, distribution, noise, state):
        mean, logstd = distribution.chunk(2, dim=-1)
        style = mean + logstd.clamp(-3, 1).exp() * noise
        cond = torch.cat([text, style], dim=-1).unsqueeze(1).expand(-1, audio.shape[1], -1)
        hidden, state = self.core(torch.cat([self.audio(audio), cond], dim=-1), state)
        return torch.cat([self.face(hidden).sigmoid(), self.pose(hidden)], dim=-1), state, self.whitebox(hidden)

    def forward(self, audio, embedding, noise, state):
        text, prior, _ = self.parameters_for_style(embedding)
        motion, state, _ = self.decode(audio, text, prior, noise, state)
        return motion, state


class HierarchicalStudent(nn.Module):
    """Nested Multi-Rate Bio-Mechanical Decoder (`H` variant, revision 3).

    - L0 Psychological Subtext & Style Prior (`STYLE=12`): conditions tonic facial baseline & postural intent.
    - L1 Slow High-Inertia Skeletal & Respiratory Branch (Native 15 Hz stride-2 GRU + biomechanical inertia
      gate alpha in [0.15, 0.45] + C0/damped upsampling): decodes Head (6D) and Body/Hands (246D) smoothly.
    - L2 Medium-Rate Facial Muscle Tension & Coarticulated Oral Branch (30 Hz GRU + L1->L2 head proprioceptive
      feedback): decodes Upper/Mid-Face FACS (`0:22`) and Oral Articulation + Emotional Mouth (`22:51`).
    - Exact ONNX tensor signature compatibility:
      `audio [B,T,67], embedding [B,512], style_noise [B,12], state [2,B,W] -> motion [B,T,303], next_state [2,B,W]`
    """

    def __init__(self, width=128):
        super().__init__()
        self.width = width
        self.w_l1 = width // 2
        self.w_l2 = width - self.w_l1

        # L0 Psychological & Semantic Intention Encoder
        self.text = nn.Sequential(
            nn.Linear(DIM, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.prior = nn.Linear(64, STYLE * 2)
        self.posterior = nn.Sequential(
            nn.Linear(64 + OUTPUT_DIM * 2, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, STYLE * 2),
        )

        cond_dim = 64 + STYLE
        self.l0_to_l1 = nn.Sequential(nn.Linear(cond_dim, 48), nn.LayerNorm(48), nn.SiLU())
        self.l0_to_l2 = nn.Sequential(nn.Linear(cond_dim, 48), nn.LayerNorm(48), nn.SiLU())
        # Tonic subtext expression offset on upper/mid-face (brows, eyelids, gaze, cheeks)
        self.l0_face_tonic = nn.Sequential(
            nn.Linear(cond_dim, 48),
            nn.SiLU(),
            nn.Linear(48, 22),
        )

        # L1 Slow High-Inertia Skeletal Branch (15 Hz stride-2 recurrence + biomechanical inertia gate)
        self.audio_l1 = nn.Sequential(nn.Linear(AUDIO_DIM, 64), nn.LayerNorm(64), nn.SiLU())
        self.gru_l1 = nn.GRU(64 + 48, self.w_l1, 2, batch_first=True)
        # Learned per-channel biomechanical interpolation/inertia weight alpha in [0.30, 0.65] (init 0.475 ~ midpoint C0)
        self.l1_inertia_logit = nn.Parameter(torch.zeros(self.w_l1))
        self.head_net = nn.Sequential(
            nn.Linear(self.w_l1, 64),
            nn.SiLU(),
            nn.Linear(64, 6),
        )
        self.body_net = nn.Sequential(
            nn.Linear(self.w_l1, 128),
            nn.SiLU(),
            nn.Linear(128, OUTPUT_DIM - 57),
        )

        # Cross-layer proprioceptive feedback: L1 Head kinematics & state -> L2 Facial Muscle Tension
        self.l1_to_l2 = nn.Sequential(
            nn.Linear(self.w_l1 + 6, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
        )
        self.coupling_gate = nn.Parameter(torch.tensor(0.5))

        # L2 Medium-Rate Facial Muscle Tension & Coarticulated Oral Branch (30 Hz)
        self.audio_l2 = nn.Sequential(nn.Linear(AUDIO_DIM, 88), nn.LayerNorm(88), nn.SiLU())
        self.gru_l2 = nn.GRU(88 + 48 + 24, self.w_l2, 2, batch_first=True)
        self.face_upper = nn.Sequential(
            nn.Linear(self.w_l2 + 48 + 24, 64),
            nn.SiLU(),
            nn.Linear(64, 22),
        )
        self.face_oral = nn.Sequential(
            nn.Linear(self.w_l2 + 88 + 48, 80),
            nn.SiLU(),
            nn.Linear(80, 29),
        )
        self.whitebox = nn.Linear(self.w_l1 + self.w_l2, TEACHER)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.constant_(self.face_upper[-1].bias, -2.6)
        nn.init.constant_(self.face_oral[-1].bias, -2.6)
        nn.init.zeros_(self.l0_face_tonic[-1].weight)
        nn.init.zeros_(self.l0_face_tonic[-1].bias)
        nn.init.zeros_(self.head_net[-1].bias)
        nn.init.zeros_(self.body_net[-1].bias)
        nn.init.normal_(self.head_net[-1].weight, std=0.01)
        nn.init.normal_(self.body_net[-1].weight, std=0.01)

    def l1_modules(self):
        return [self.audio_l1, self.gru_l1, self.head_net, self.body_net, self.l0_to_l1]

    def l2_modules(self):
        return [self.audio_l2, self.gru_l2, self.face_upper, self.face_oral, self.l0_to_l2, self.l0_face_tonic]

    def parameters_for_style(self, embedding, target=None, mask=None):
        text = self.text(embedding)
        prior = self.prior(text)
        if target is None:
            return text, prior, prior
        coverage = mask.sum(dim=1).clamp_min(1)
        mean = (target * mask).sum(dim=1) / coverage
        speed = ((target[:, 1:] - target[:, :-1]).abs() * mask[:, 1:] * mask[:, :-1]).sum(dim=1) / coverage
        return text, prior, self.posterior(torch.cat([text, mean, speed], dim=-1))

    def decode(self, audio, text, distribution, noise, state, detach_l1_to_l2=False, enable_coupling=True):
        mean, logstd = distribution.chunk(2, dim=-1)
        style = mean + logstd.clamp(-3, 1).exp() * noise
        l0_cond = torch.cat([text, style], dim=-1)

        state_l1 = state[:, :, : self.w_l1].contiguous()
        state_l2 = state[:, :, self.w_l1 :].contiguous()

        # --- L1 Slow Skeletal & Respiratory Branch (15 Hz stride-2 + biomechanical inertia upsampling) ---
        a_l1 = self.audio_l1(audio)
        a_15hz = F.avg_pool1d(a_l1.transpose(1, 2), kernel_size=2, stride=2, ceil_mode=True).transpose(1, 2)
        c_l1_base = self.l0_to_l1(l0_cond)
        c_l1_15hz = c_l1_base.unsqueeze(1).expand(-1, a_15hz.size(1), -1)
        h_15hz, next_state_l1 = self.gru_l1(torch.cat([a_15hz, c_l1_15hz], dim=-1), state_l1)

        # Exact stateful 15 Hz -> 30 Hz symmetric C0 midpoint upsampling + biomechanical velocity gate
        gate = 0.15 + 0.30 * torch.sigmoid(self.l1_inertia_logit)
        h_prev = torch.cat([state_l1[-1:].transpose(0, 1), h_15hz[:, :-1, :]], dim=1)
        h_even = 0.5 * (h_prev + h_15hz)
        h_odd = h_15hz
        h_l1_30hz = (2.0 * gate) * torch.stack([h_even, h_odd], dim=2).flatten(1, 2)[:, : audio.size(1), :]

        head6d = self.head_net(h_l1_30hz)
        body6d = self.body_net(h_l1_30hz)

        # --- Cross-Layer Proprioception (L1 Head -> L2 Upper/Mid-Face Tension) ---
        if enable_coupling:
            l1_signal = torch.cat([h_l1_30hz, head6d], dim=-1)
            if detach_l1_to_l2:
                l1_signal = l1_signal.detach()
            proprio = torch.tanh(self.coupling_gate) * self.l1_to_l2(l1_signal)
        else:
            proprio = h_l1_30hz.new_zeros((audio.size(0), audio.size(1), 24))

        # --- L2 30 Hz Facial Muscle Tension & Coarticulated Oral Branch ---
        a_l2 = self.audio_l2(audio)
        c_l2_base = self.l0_to_l2(l0_cond)
        c_l2_30hz = c_l2_base.unsqueeze(1).expand(-1, audio.size(1), -1)
        h_l2, next_state_l2 = self.gru_l2(torch.cat([a_l2, c_l2_30hz, proprio], dim=-1), state_l2)

        tonic_upper = self.l0_face_tonic(l0_cond).unsqueeze(1)
        face_upper = torch.sigmoid(self.face_upper(torch.cat([h_l2, c_l2_30hz, proprio], dim=-1)) + tonic_upper)
        face_oral = torch.sigmoid(self.face_oral(torch.cat([h_l2, a_l2, c_l2_30hz], dim=-1)))

        motion = torch.cat([face_upper, face_oral, head6d, body6d], dim=-1)
        next_state = torch.cat([next_state_l1, next_state_l2], dim=-1)
        white = self.whitebox(torch.cat([h_l1_30hz, h_l2], dim=-1))
        return motion, next_state, white

    def forward(self, audio, embedding, noise, state):
        text, prior, _ = self.parameters_for_style(embedding)
        motion, next_state, _ = self.decode(audio, text, prior, noise, state)
        return motion, next_state


def build_student(width=128, variant="B"):
    return HierarchicalStudent(width) if variant == "H" else Student(width)


def load_student_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    variant = ckpt.get("variant", "B")
    model = build_student(ckpt["width"], variant=variant).to(device)
    model.load_state_dict(ckpt["state"])
    return model
