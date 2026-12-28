"""The data that passes between components."""

from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel

RetrieverKind = Literal["dense", "bm25", "hybrid"]

_NAMESPACE = uuid5(NAMESPACE_URL, "mp4")


def stable_id(*parts: object) -> UUID:
    """The same parts always give the same id, so re-ingesting a file adds nothing new."""
    return uuid5(_NAMESPACE, "\x1f".join(str(p) for p in parts))


class Document(BaseModel):
    id: UUID
    content: str
    metadata: dict  # source, title, page_count, sha256, page_starts: list[int]


class Chunk(BaseModel):
    id: UUID
    content: str
    metadata: dict  # document_id, source, page_number, start_char, end_char, chunk_index


class RetrievalResult(BaseModel):
    chunk: Chunk
    score: float
    retriever_type: RetrieverKind


class RerankResult(BaseModel):
    chunk: Chunk
    score: float
    original_rank: int


class Citation(BaseModel):
    number: int
    chunk_id: UUID
    source: str
    page_number: int
    text_snippet: str
    relevance_score: float


class QAResponse(BaseModel):
    query: str
    answer: str
    covered: bool
    citations: list[Citation]
    chunks_used: list[Chunk]
    latency_s: float


class IngestReport(BaseModel):
    ingested: list[str]  # file names
    skipped: dict[str, str]  # file name (the path, if the name repeats) -> why
    chunks: int
    seconds: float
