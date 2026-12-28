"""Second-stage ranking of the first-stage candidates: a local cross-encoder or Cohere Rerank."""

import os
from abc import abstractmethod

from .base import BaseReranker
from .retrieval import check_query
from .schemas import RerankResult, RetrievalResult


class RerankError(RuntimeError):
    """A hosted reranker failed; the message is one line, fit to show."""


class _ScoringReranker(BaseReranker):
    @abstractmethod
    def _scores(self, query: str, texts: list[str]) -> list[float]:
        """One score per text, in the texts' order."""

    def rerank(self, query: str, results: list[RetrievalResult], top_k: int) -> list[RerankResult]:
        """The best `top_k` of `results`; `original_rank` counts from 1."""
        check_query(query)
        if not results:
            return []
        scores = self._scores(query, [r.chunk.content for r in results])
        ranked = [
            RerankResult(chunk=r.chunk, score=float(score), original_rank=rank)
            for rank, (r, score) in enumerate(zip(results, scores, strict=True), start=1)
        ]
        return sorted(ranked, key=lambda r: -r.score)[:top_k]


class CrossEncoderReranker(_ScoringReranker):
    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder  # slow to import

        self.model = CrossEncoder(model)

    def _scores(self, query: str, texts: list[str]) -> list[float]:
        return list(self.model.predict([(query, t) for t in texts], show_progress_bar=False))


class CohereReranker(_ScoringReranker):
    """Sends the question and the candidate passages to Cohere's hosted API."""

    def __init__(self, model: str):
        try:
            import cohere
        except ImportError as error:
            raise RuntimeError(
                f"reranker {model!r} needs the Cohere package: uv sync --extra cohere"
            ) from error
        api_key = os.environ.get("COHERE_API_KEY")
        if not api_key:
            raise RuntimeError(f"reranker {model!r} needs the COHERE_API_KEY environment variable")
        self.model = model
        self.client = cohere.ClientV2(api_key=api_key)

    def _scores(self, query: str, texts: list[str]) -> list[float]:
        try:
            response = self.client.rerank(
                model=self.model, query=query, documents=texts, top_n=len(texts)
            )
            scores = [0.0] * len(texts)
            for result in response.results:
                scores[result.index] = result.relevance_score
        # The SDK and its HTTP library raise many types, whose text is long and holds headers.
        except Exception as error:
            status = getattr(error, "status_code", None)
            why = f"status {status}" if status else type(error).__name__
            advice = (
                "the API key was refused, so check COHERE_API_KEY"
                if status in (401, 403)
                else "try again shortly"
            )
            raise RerankError(f"Cohere rerank failed ({why}): {advice}") from error
        return scores
