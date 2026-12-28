"""Settings read from YAML. A misspelt key is an error, never a silent default."""

import hashlib
import json
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import RetrieverKind


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChunkerSettings(_Strict):
    kind: Literal["fixed", "recursive", "semantic"]
    # all-MiniLM-L6-v2 cuts its input at 256 word pieces, so chunks stay well under that.
    size: int = Field(200, gt=0, le=200)
    overlap: int = Field(40, ge=0)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> Self:
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        return self


class EmbedderSettings(_Strict):
    model: str


class RetrieverSettings(_Strict):
    kind: RetrieverKind
    alpha: float = Field(0.5, ge=0, le=1)  # weight of the dense score in hybrid retrieval


class RerankerSettings(_Strict):
    model: str | None = None
    pool: int = Field(20, gt=0)  # candidates handed to the reranker


class LLMSettings(_Strict):
    model: str
    base_url: str | None = None
    # The name of the variable, never the key itself.
    api_key_env: Literal["OPENAI_API_KEY", "LOCAL_LLM_API_KEY"] = "OPENAI_API_KEY"


class Settings(_Strict):
    chunker: ChunkerSettings
    embedder: EmbedderSettings
    retriever: RetrieverSettings
    reranker: RerankerSettings = RerankerSettings()
    llm: LLMSettings
    top_k: int = Field(5, gt=0)

    @model_validator(mode="after")
    def _pool_holds_top_k(self) -> Self:
        if self.reranker.model is not None and self.reranker.pool < self.top_k:
            raise ValueError(
                f"reranker.pool ({self.reranker.pool}) must be at least top_k ({self.top_k})"
            )
        return self

    def index_key(self) -> str:
        """Identifies what a built index depends on; search-time settings can change freely."""
        built_from = {"chunker": self.chunker.model_dump(), "embedder": self.embedder.model_dump()}
        return hashlib.sha256(json.dumps(built_from, sort_keys=True).encode()).hexdigest()[:16]


def load_settings(path: Path) -> Settings:
    return Settings.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
