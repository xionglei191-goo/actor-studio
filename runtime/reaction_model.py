"""Capacity-controlled causal decoder. All three action groups can independently stay quiet."""
import torch
from torch import nn

from runtime.reaction_spec import BODY_DIM, CONTEXT, FACE_DIM, INPUT_DIM, POSE_DIM

SIZES = {"small": (128, 4, 4), "large": (512, 8, 8)}


class ReactionModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        width, depth, heads = SIZES[size]
        self.input = nn.Linear(INPUT_DIM, width)
        self.position = nn.Parameter(torch.empty(CONTEXT, width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True,
            norm_first=True) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, POSE_DIM + 9)
        self.register_buffer("future", torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1), persistent=False)

    def forward(self, observations):
        length = observations.shape[1]
        x = self.input(observations) + self.position[:length]
        for block in self.blocks:
            x = block(x, src_mask=self.future[:length, :length], is_causal=True)
        out = self.output(self.norm(x))
        body, face, micro, gate, duration, spread = torch.split(
            out, [BODY_DIM, FACE_DIM, FACE_DIM, 3, 3, 3], dim=-1)
        pose = torch.cat((body.tanh(), face.sigmoid(), micro.tanh()), dim=-1)
        return pose, gate, duration.sigmoid(), 0.02 + 0.48 * spread.sigmoid()
