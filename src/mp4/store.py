"""Exact cosine search over unit-length vectors, using a flat FAISS inner-product index."""

import json
from pathlib import Path
from uuid import UUID

import faiss
import numpy as np

from .base import BaseVectorStore


class FaissStore(BaseVectorStore):
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.ids: list[UUID] = []  # ids[row] belongs to the index's row

    def add(self, ids: list[UUID], vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if vectors.shape != (len(ids), self.dim):
            raise ValueError(f"expected vectors of shape {(len(ids), self.dim)}, {vectors.shape=}")
        if len(set(ids)) != len(ids) or set(ids) & set(self.ids):
            raise ValueError("an id is already stored or given twice")
        self.index.add(vectors)
        self.ids += ids

    def search(self, vector: np.ndarray, k: int) -> list[tuple[UUID, float]]:
        k = min(k, len(self.ids))
        if k < 1:
            return []
        query = np.ascontiguousarray(vector, dtype="float32").reshape(1, self.dim)
        scores, rows = self.index.search(query, k)
        return [
            (self.ids[row], float(score)) for row, score in zip(rows[0], scores[0], strict=True)
        ]

    def save(self, dir: Path) -> None:
        dir = Path(dir)
        dir.mkdir(parents=True, exist_ok=True)
        # Python writes the bytes because FAISS's own file functions fail on Windows when the
        # path has characters outside the system code page.
        (dir / "index.faiss").write_bytes(faiss.serialize_index(self.index).tobytes())
        (dir / "ids.json").write_text(json.dumps([str(i) for i in self.ids]), encoding="utf-8")

    def load(self, dir: Path) -> None:
        dir = Path(dir)
        data = np.frombuffer((dir / "index.faiss").read_bytes(), dtype="uint8")
        index = faiss.deserialize_index(data)
        ids = [UUID(i) for i in json.loads((dir / "ids.json").read_text(encoding="utf-8"))]
        if index.d != self.dim:
            raise ValueError(f"the saved index has dimension {index.d}, not {self.dim}")
        if index.ntotal != len(ids):
            raise ValueError(f"the saved index has {index.ntotal} vectors for {len(ids)} ids")
        self.index, self.ids = index, ids
