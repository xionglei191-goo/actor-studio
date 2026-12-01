"""Frozen text features with the same packing for captures, teacher and player."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIM = 512


class Semantics:
    def __init__(self, path=None):
        from transformers import AutoModel, AutoTokenizer
        path = str(path or os.environ.get("ACTOR_TEXT_MODEL", ROOT / ".cache/bge-small-zh"))
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(path, local_files_only=True).eval()

    @lru_cache(maxsize=128)
    def encode(self, text, history=""):
        import torch
        if not (text.strip() or history.strip()):
            return np.zeros(DIM, dtype=np.float32)
        tokens = self.tokenizer(history[-320:], text[:220], truncation="longest_first",
                                max_length=256, return_tensors="pt")
        with torch.inference_mode():
            vector = self.encoder(**tokens).last_hidden_state[0, 0]
            return torch.nn.functional.normalize(vector, dim=0).cpu().numpy().copy()
