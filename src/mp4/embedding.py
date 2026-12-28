"""Turn texts into unit-length vectors."""

import hashlib
import logging
import os
import re
from pathlib import Path

import numpy as np

from .base import BaseEmbedder

log = logging.getLogger(__name__)


class STEmbedder(BaseEmbedder):
    """A SentenceTransformers model, run locally."""

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer  # slow to import

        self.name = model
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        vectors = self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype="float32")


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


class EmbeddingCache:
    """Keeps vectors on disk, one file per model, so that a text is only embedded once."""

    def __init__(self, dir: Path):
        self.dir = Path(dir)

    def embed(self, embedder: BaseEmbedder, texts: list[str]) -> np.ndarray:
        path = self.dir / (re.sub(r"[^\w.-]", "_", embedder.name) + ".npz")
        stored = self._read(path, embedder.dim)
        keys = [hashlib.sha256(f"{embedder.name}\0{t}".encode()).hexdigest() for t in texts]
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in stored}
        if missing:
            stored.update(zip(missing, embedder.embed(list(missing.values())), strict=True))
            self._write(path, stored)
        if not keys:
            return np.zeros((0, embedder.dim), dtype="float32")
        return np.stack([stored[k] for k in keys])

    def _read(self, path: Path, dim: int) -> dict[str, np.ndarray]:
        if not path.exists():
            return {}
        try:
            with np.load(path, allow_pickle=False) as data:
                keys, vectors = data["keys"], data["vectors"]
            if vectors.shape != (len(keys), dim):
                raise ValueError(f"expected {(len(keys), dim)} vectors, got {vectors.shape}")
        # A damaged file can fail in many ways inside zipfile and numpy, and it is only a cache.
        except Exception as error:  # noqa: BLE001
            log.warning("rebuilding the embedding cache %s: %s", path, error)
            return {}
        return dict(zip(keys.tolist(), vectors, strict=True))

    def _write(self, path: Path, stored: dict[str, np.ndarray]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written aside and renamed, so an interrupted run leaves the old file whole.
        partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
        with partial.open("wb") as file:
            np.savez(file, keys=np.array(list(stored)), vectors=np.stack(list(stored.values())))
        partial.replace(path)
