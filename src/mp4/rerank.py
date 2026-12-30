"""Second-stage ranking of the first-stage candidates: a local cross-encoder, Cohere Rerank or a
GPT model."""

import hashlib
import json
import os
import time
from abc import abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field

from .base import BaseLLM, BaseReranker
from .files import retried, save_json
from .llm import BadReply, LLMError, Refused
from .passages import build_prompt
from .retrieval import check_query
from .schemas import RerankResult, RetrievalResult

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "rerank_v1.md"


class RerankError(RuntimeError):
    """A hosted reranker failed; the message is one line, fit to show."""


class UnusableOrder(RerankError):
    """A model gave no order for this question's passages. Another question may well get one."""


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

        # Without a device it takes the GPU if there is one.
        self.model = CrossEncoder(model)

    def _scores(self, query: str, texts: list[str]) -> list[float]:
        return list(self.model.predict([(query, t) for t in texts], show_progress_bar=False))


class HashReranker(_ScoringReranker):
    """Offline stand-in for a model: an order that looks random and is the same each time."""

    def __init__(self, name: str):
        self.name = name

    def _scores(self, query: str, texts: list[str]) -> list[float]:
        digests = (hashlib.sha256(f"{self.name}\0{query}\0{t}".encode()) for t in texts)
        return [int.from_bytes(d.digest()[:4], "big") / 2**32 for d in digests]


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


class Order(BaseModel):
    order: list[int]  # passage numbers, the best first


class SavedOrder(Order):
    seconds: float = Field(ge=0, allow_inf_nan=False)  # how long the model took


class SavedReplies:
    """A folder with one file for each request that was answered.

    A file is named by a hash of the request and holds only the order and the time, because the
    passages are licensed separately and some of the questions are held out.
    """

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def find(self, key: str, count: int) -> SavedOrder | None:
        """The reply to a request with `count` passages. A damaged file counts as none."""
        path = self.folder / f"{key}.json"
        try:
            saved = SavedOrder.model_validate_json(retried(path.read_bytes))
        except (FileNotFoundError, ValueError):
            return None
        return saved if _problem(saved.order, count) is None else None

    def save(self, key: str, reply: SavedOrder) -> None:
        save_json(self.folder / f"{key}.json", reply.model_dump())


class LLMReranker(BaseReranker):
    """Asks a model for the order, in one call for each search.

    With `replies` a request that was answered before is not sent again. How long its answer took
    is added to `seconds_saved`.
    """

    def __init__(self, llm: BaseLLM, model: str, replies: SavedReplies | None = None):
        self.llm, self.model, self.replies = llm, model, replies

    def rerank(self, query: str, results: list[RetrievalResult], top_k: int) -> list[RerankResult]:
        """The best `top_k` of `results`. A score only tells the place: 1, 1/2, 1/3 and so on."""
        check_query(query)
        if not results:
            return []
        named = self._order(build_prompt(query, [r.chunk for r in results]), len(results))
        # What the model leaves out keeps the first stage's order, behind what it names.
        order = dict.fromkeys([*named, *range(1, len(results) + 1)])
        return [
            RerankResult(chunk=results[n - 1].chunk, score=1 / place, original_rank=n)
            for place, n in enumerate(order, 1)
        ][:top_k]

    def _order(self, prompt: str, count: int) -> list[int]:
        system = PROMPT.read_text(encoding="utf-8")
        if self.replies is None:
            return self._ask(prompt, system, count)
        key = hashlib.sha256(json.dumps([self.model, system, prompt]).encode()).hexdigest()
        if saved := self.replies.find(key, count):
            self.seconds_saved += saved.seconds
            self.replies_saved += 1
            return saved.order
        started = time.perf_counter()
        order = self._ask(prompt, system, count)
        self.replies.save(key, SavedOrder(order=order, seconds=time.perf_counter() - started))
        return order

    def _ask(self, first: str, system: str, count: int) -> list[int]:
        """The numbers that the model names, each once, asking again if they cannot be used."""
        prompt = first
        for _ in range(2):
            try:
                order = self.llm.structured(prompt, system, Order).order
            except LLMError as error:
                # Only its kind: the rest can repeat what was sent, and be long.
                failure = UnusableOrder if isinstance(error, BadReply | Refused) else RerankError
                raise failure(f"{self.model} did not order the passages: {error.kind}") from error
            if (problem := _problem(order, count)) is None:
                return list(dict.fromkeys(order))
            prompt = f"{first}\n\nYour previous reply was rejected: {problem}. Answer again."
        raise UnusableOrder(f"{self.model} gave an order that cannot be used, twice: {problem}")


def _problem(order: list[int], count: int) -> str | None:
    if not order:
        return "it names no passage"
    if outside := [n for n in order if not 1 <= n <= count]:
        return f"{outside[0]} names no passage; they run from 1 to {count}"
    return None


def rules_fingerprint() -> str:
    """What a model is told about ordering passages, for a result to say what it was made from."""
    rules = PROMPT.read_text(encoding="utf-8")  # as it is sent, whatever its line ends are
    return f"{PROMPT.name} {hashlib.sha256(rules.encode()).hexdigest()}"
