"""Build an index from PDFs, save it, load it and search it.

A saved index is a folder holding the chunks, their vectors and a manifest. The manifest says what
the index was built with, so that it is never searched under settings it does not fit.
"""

import json
import time
from pathlib import Path

import numpy as np

from .base import BaseChunker, BaseEmbedder, BaseReranker
from .config import Settings
from .llm import UsageMeter
from .load import PdfError, load_pdf
from .registry import build, build_chunker, build_embedder, build_reranker
from .schemas import Chunk, IngestReport, RetrievalResult

# Raise it when a saved folder can no longer be read the same way, or when the same settings can
# give other chunk boundaries than before: the index key covers only the settings.
_FORMAT = 1
_MANIFEST = "index.json"
_PARTIAL = _MANIFEST + ".partial"
_CHUNKS = "chunks.jsonl"
_VECTORS = "vectors.npy"


class IndexMismatch(Exception):
    """A saved index does not fit the settings it is being loaded with."""


class IngestError(Exception):
    """None of the files gave anything to index."""

    def __init__(self, skipped: dict[str, str]):
        reasons = "".join(f"\n  {name}: {why}" for name, why in skipped.items())
        super().__init__(f"no PDF could be ingested{reasons}")
        self.skipped = skipped


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        chunks: list[Chunk],
        vectors: np.ndarray | None,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
    ):
        self.settings = settings
        self.chunks = chunks
        self.vectors = vectors  # one row per chunk; None for BM25, which needs none
        self.retriever = build(settings, chunks, vectors, embedder)
        self.reranker = reranker

    @classmethod
    def ingest(
        cls,
        paths: list[Path],
        settings: Settings,
        chunker: BaseChunker | None = None,
        meter: UsageMeter | None = None,
    ) -> tuple["Pipeline", IngestReport]:
        """Index the PDFs. A file that cannot be used is reported and the rest carry on.

        `chunker` is a stand-in for the one that the settings name, for a run without models.
        `meter` counts the calls of a reranker that is a GPT model, which needs one.
        """
        started = time.perf_counter()
        # Built first, so that a missing key stops the run before the slow work.
        reranker = build_reranker(settings, meter)
        embedder = None if settings.retriever.kind == "bm25" else build_embedder(settings)
        chunker = chunker or build_chunker(settings, embedder)

        chunks: list[Chunk] = []
        ingested: list[str] = []
        skipped: dict[str, str] = {}
        first_with: dict[str, str] = {}  # sha256 -> the file that brought that content
        for path in map(Path, paths):
            try:
                document = load_pdf(path)
            except PdfError as error:
                reason = error.reason
            else:
                sha256 = document.metadata["sha256"]
                if sha256 in first_with:
                    reason = f"same content as {first_with[sha256]}"
                elif found := chunker.chunk(document):
                    first_with[sha256] = path.name
                    ingested.append(path.name)
                    chunks += found
                    continue
                else:
                    reason = "has no text to index"
            skipped[str(path) if path.name in skipped else path.name] = reason
        if not chunks:
            raise IngestError(skipped)

        vectors = embedder.embed([c.content for c in chunks]) if embedder else None
        pipeline = cls(settings, chunks, vectors, embedder, reranker)
        report = IngestReport(
            ingested=ingested,
            skipped=skipped,
            chunks=len(chunks),
            seconds=time.perf_counter() - started,
        )
        return pipeline, report

    @staticmethod
    def check_output(dir: Path) -> None:
        """Refuse to write an index over anything else. Cheap, so callers can ask early."""
        dir = Path(dir)
        ours = {_MANIFEST, _PARTIAL, _CHUNKS, _VECTORS}
        if dir.is_dir():
            if any(p.name not in ours for p in dir.iterdir()):
                raise ValueError(f"{dir} holds other files, so it is not an index folder")
        elif dir.exists():
            raise ValueError(f"{dir} is a file, so it is not an index folder")

    def save(self, dir: Path) -> None:
        """Write the index. The manifest goes last: without it the folder does not load."""
        dir = Path(dir)
        self.check_output(dir)
        dir.mkdir(parents=True, exist_ok=True)
        (dir / _MANIFEST).unlink(missing_ok=True)
        lines = "".join(c.model_dump_json() + "\n" for c in self.chunks)
        (dir / _CHUNKS).write_bytes(lines.encode("utf-8"))
        if self.vectors is None:
            (dir / _VECTORS).unlink(missing_ok=True)
        else:
            np.save(dir / _VECTORS, self.vectors, allow_pickle=False)
        manifest = {
            "format": _FORMAT,
            "index_key": self.settings.index_key(),
            "chunker": self.settings.chunker.model_dump(),
            "embedder": self.settings.embedder.model,
            "chunks": len(self.chunks),
            "has_vectors": self.vectors is not None,
        }
        (dir / _PARTIAL).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (dir / _PARTIAL).replace(dir / _MANIFEST)

    @classmethod
    def load(cls, dir: Path, settings: Settings, meter: UsageMeter | None = None) -> "Pipeline":
        """Open a saved index without embedding its text again. `meter` is as for `ingest`."""
        dir = Path(dir)
        try:
            manifest = json.loads((dir / _MANIFEST).read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise FileNotFoundError(f"no complete index in {dir}: run ingest first") from error
        _check_fits(dir, manifest, settings)

        # Split on newlines only: the text itself may hold other line separators.
        lines = (dir / _CHUNKS).read_bytes().decode("utf-8").split("\n")
        chunks = [Chunk.model_validate_json(line) for line in lines if line.strip()]
        if len(chunks) != manifest["chunks"]:
            raise ValueError(
                f"the index in {dir} is damaged: {len(chunks)} chunks, not {manifest['chunks']}"
            )
        dense = settings.retriever.kind != "bm25"
        try:
            vectors = (
                np.load(dir / _VECTORS, allow_pickle=False) if manifest["has_vectors"] else None
            )
        except EOFError as error:  # what NumPy says of an empty file
            raise ValueError(f"the index in {dir} is damaged: {_VECTORS} is empty") from error
        embedder = build_embedder(settings) if dense else None
        return cls(settings, chunks, vectors, embedder, build_reranker(settings, meter))

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """The best `top_k` chunks, reranked from a wider pool when a reranker is set."""
        top_k = self.settings.top_k if top_k is None else top_k
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.reranker is None:
            return self.retriever.retrieve(query, top_k)
        pool = self.retriever.retrieve(query, max(self.settings.reranker.pool, top_k))
        kind = self.settings.retriever.kind
        return [
            RetrievalResult(chunk=r.chunk, score=r.score, retriever_type=kind)
            for r in self.reranker.rerank(query, pool, top_k)
        ]


def _check_fits(dir: Path, manifest: dict, settings: Settings) -> None:
    if manifest.get("format") != _FORMAT:
        raise IndexMismatch(
            f"the index in {dir} has format {manifest.get('format')}, not {_FORMAT}: rebuild it"
        )
    if manifest["index_key"] != settings.index_key():
        raise IndexMismatch(
            f"the index in {dir} was built with chunker {json.dumps(manifest['chunker'])} and "
            f"embedder {manifest['embedder']!r}, but the settings ask for chunker "
            f"{json.dumps(settings.chunker.model_dump())} and embedder "
            f"{settings.embedder.model!r}: rebuild it"
        )
    kind = settings.retriever.kind
    if kind != "bm25" and not manifest["has_vectors"]:
        raise IndexMismatch(
            f"the index in {dir} was built for BM25 and has no vectors, which {kind} retrieval "
            "needs: rebuild it"
        )


def seconds_saved(pipeline: Pipeline) -> float:
    """How long the reranker's replies took that were read from a file and not waited for."""
    return getattr(getattr(pipeline, "reranker", None), "seconds_saved", 0.0)
