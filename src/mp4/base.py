"""The interfaces each swappable component implements."""

from abc import ABC, abstractmethod
from pathlib import Path
from uuid import UUID

import numpy as np
from pydantic import BaseModel

from .schemas import Chunk, Document, RerankResult, RetrievalResult


class BaseChunker(ABC):
    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]: ...


class BaseEmbedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """One L2-normalised row per text."""


class BaseVectorStore(ABC):
    @abstractmethod
    def add(self, ids: list[UUID], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, vector: np.ndarray, k: int) -> list[tuple[UUID, float]]: ...

    @abstractmethod
    def save(self, dir: Path) -> None: ...

    @abstractmethod
    def load(self, dir: Path) -> None: ...


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]: ...


class BaseReranker(ABC):
    @abstractmethod
    def rerank(
        self, query: str, results: list[RetrievalResult], top_k: int
    ) -> list[RerankResult]: ...


class BaseLLM(ABC):
    @abstractmethod
    def generate(
        self, prompt: str, system_prompt: str, temperature: float | None = None
    ) -> str: ...

    @abstractmethod
    def structured[T: BaseModel](
        self,
        prompt: str,
        system_prompt: str,
        response_model: type[T],
        temperature: float | None = None,
    ) -> T: ...
