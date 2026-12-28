"""Turn texts into unit-length vectors."""

import hashlib
import re

import numpy as np

from .base import BaseEmbedder


class HashEmbedder(BaseEmbedder):
    """Offline stand-in for a model: a deterministic bag-of-words hashing embedder."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash-bow-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in zip(out, texts, strict=True):
            for word in re.findall(r"\w+", text.lower()):
                digest = hashlib.sha256(word.encode()).digest()
                row[int.from_bytes(digest[:8], "big") % self.dim] += 1.0
            if not row.any():
                row[0] = 1.0  # a text with no words still needs a unit-length row
        return out / np.linalg.norm(out, axis=1, keepdims=True)
