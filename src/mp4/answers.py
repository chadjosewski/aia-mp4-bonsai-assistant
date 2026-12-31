"""Answers saved to be scored: what one setup said to each question, and from which passages.

A saved answer names passages by id and page only, because the book's text is licensed separately.
A hash of each passage tells later whether the same text is found again.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import UUID

from pydantic import BaseModel, TypeAdapter

from .answer import PROMPT, AnswerError, DraftAnswer, _snippet, answer, build_prompt
from .base import BaseLLM
from .config import LLMSettings, Settings
from .files import save_json
from .llm import BadReply, LLMError, Refused, _estimate_tokens
from .pipeline import Pipeline
from .questions import CHARS_PER_TOKEN, Estimate
from .registry import has_hosted_reranker
from .relevance import BAD_QUESTIONS, _hash, text_hash
from .rerank import UnusableOrder
from .schemas import Chunk, Citation, QAResponse, stable_id

log = logging.getLogger(__name__)

AnswerSet = Literal["tune", "held_out", "not_covered"]
_BAD_CITATIONS = "the citations could not be trusted, twice"
REPEATS = 3  # how often a question that the book does not answer is asked


class AnswersMismatch(ValueError):
    """Saved answers do not fit the questions, passages or settings they are used with."""


class UncoveredQuestion(BaseModel):
    """A question that the book does not answer, so that declining it is right."""

    id: str
    question: str


class SavedPassage(BaseModel):
    chunk_id: UUID
    page_number: int
    text: str  # its `text_hash`


class SavedCitation(BaseModel):
    """A `Citation` without its excerpt, which is dropped when one is made from the other."""

    number: int
    chunk_id: UUID
    source: str
    page_number: int
    relevance_score: float


class SavedAnswer(BaseModel):
    id: str  # of the question
    repeat: int = 1
    question: str  # the fingerprint of its wording
    error: str | None = None  # why there is no answer; the rest is then empty
    answer: str = ""
    covered: bool = False
    citations: list[SavedCitation] = []
    passages: list[SavedPassage] = []  # all that the model was given, best first
    latency_s: float | None = None

    @property
    def declined(self) -> bool:
        return self.error is None and not self.covered


class AnswerFile(BaseModel):
    setup: str
    config: Settings
    asked: AnswerSet
    made_from: dict[str, str]  # what every answer depends on -> its fingerprint
    expected: int  # how many answers there are when the run is complete
    answers: list[SavedAnswer]


class Asked(NamedTuple):
    id: str
    question: str
    repeat: int = 1


def load_uncovered(path: Path) -> list[UncoveredQuestion]:
    questions = TypeAdapter(list[UncoveredQuestion]).validate_json(Path(path).read_bytes())
    ids = [q.id for q in questions]
    if not questions or len(set(ids)) < len(ids) or not all(q.question.strip() for q in questions):
        raise ValueError(f"{path} needs questions that are not blank, each with an id of its own")
    return questions


def load_answers(path: Path) -> AnswerFile:
    return AnswerFile.model_validate_json(Path(path).read_bytes())


def question_hash(question: str) -> str:
    return _hash(question)


def prompt_fingerprints(llm: LLMSettings, model: str) -> dict[str, str]:
    """What is sent beside the question and its passages, and where to."""
    sample = Chunk(id=stable_id("sample"), content="passage", metadata={})
    return {
        "prompt": f"{PROMPT.name} {_hash(PROMPT.read_text(encoding='utf-8'))}",
        "message": _hash(build_prompt("question", [sample])),
        "reply": _hash(DraftAnswer.model_json_schema()),
        "server": llm.base_url or "OpenAI",
        "model": model,
    }


def estimate(asked: Sequence[Asked], pipeline: Pipeline) -> Estimate:
    """What answering from the start would send if no answer were asked for twice. Makes no call,
    so where a paid service orders the passages it counts those of the first stage instead."""
    top_k, unpaid = None, pipeline
    if has_hosted_reranker(pipeline.settings):
        top_k, unpaid = pipeline.settings.top_k, pipeline.retriever
    system = PROMPT.read_text(encoding="utf-8")
    sizes = []
    for each in asked:
        if found := unpaid.retrieve(each.question, top_k):
            request = {
                "messages": [system, build_prompt(each.question, [r.chunk for r in found])],
                "response_format": DraftAnswer.model_json_schema(),
            }
            sizes.append(_estimate_tokens(request))
    return Estimate(len(sizes), sum(sizes) // CHARS_PER_TOKEN)


def search_note(settings: Settings) -> str:
    """What the searches send beside that estimate, if anything, as a line to print."""
    if not has_hosted_reranker(settings):
        return ""
    return (
        f"\nEach search also sends up to {settings.reranker.pool} passages to "
        f"{settings.reranker.model}, which is paid for and is not in that figure, "
        "unless its reply is saved."
    )


# --- A run


def answer_all(
    asked: Sequence[Asked],
    pipeline: Pipeline,
    llm: BaseLLM,
    *,
    path: Path,
    head: AnswerFile,
    before: Callable[[], None] = lambda: None,
) -> list[SavedAnswer]:
    """Answer every question, saving each to `path` as it is made.

    `head` is the file without its answers. The same call again continues a run that stopped. An
    answer that failed is saved as failed and not asked for again: trying until one succeeds would
    hide how often the system fails. A service that fails stops the run instead, and so do
    refusals of several questions next to each other. Those are not saved, so they are asked again.

    `before` is called once what is saved was found to fit, and before anything is asked.
    """
    done = _saved(path, head, asked)
    before()

    def save() -> None:
        made = [done[a.id, a.repeat] for a in asked if (a.id, a.repeat) in done]
        save_json(path, head.model_copy(update={"answers": made}).model_dump(mode="json"))

    refused: list[tuple[str, int]] = []  # in a row
    for each in asked:
        key = each.id, each.repeat
        if key in done:
            refused = []  # a resume asks only for what is missing, which may lie far apart
            continue
        done[key], was_refused = _answer(each, pipeline, llm)
        refused = [*refused, key] if was_refused else []
        # By question: one that is asked three times is refused three times.
        questions = list(dict.fromkeys(ident for ident, _ in refused))
        if len(questions) == BAD_QUESTIONS:
            why = done[key].error
            for each_refused in refused:
                del done[each_refused]
            save()
            raise LLMError(
                f"{BAD_QUESTIONS} questions in a row were refused ({', '.join(questions)}), the "
                f"last because {why}"
            )
        save()
        log.info("%s: %s", each.id, "failed" if done[key].error else "answered")
    return [done[a.id, a.repeat] for a in asked]


def _saved(
    path: Path, head: AnswerFile, asked: Sequence[Asked]
) -> dict[tuple[str, int], SavedAnswer]:
    if not path.exists():
        return {}
    earlier = load_answers(path)
    changed = [k for k in head.made_from if earlier.made_from.get(k) != head.made_from[k]]
    if (earlier.setup, earlier.asked) != (head.setup, head.asked):
        changed.append("setup or set of questions")
    if changed:
        raise AnswersMismatch(
            f"{path} was made from another {' and '.join(changed)}: write to another folder, or "
            "run it again as it was"
        )
    wording = {(a.id, a.repeat): question_hash(a.question) for a in asked}
    done = {(a.id, a.repeat): a for a in earlier.answers}
    if other := sorted({k[0] for k, a in done.items() if wording.get(k) != a.question}):
        raise AnswersMismatch(f"{path} has answers to other questions, among them {other[0]}")
    return done


def _answer(asked: Asked, pipeline: Pipeline, llm: BaseLLM) -> tuple[SavedAnswer, bool]:
    """The answer, and whether there is none because the server refused the question."""
    about = {"id": asked.id, "repeat": asked.repeat, "question": question_hash(asked.question)}
    try:
        made = answer(asked.question, pipeline, llm)
    except UnusableOrder as error:  # its message holds no text of the model's or a passage's
        log.info("%s: %s", asked.id, error)
        return SavedAnswer(**about, error=str(error)), isinstance(error.__cause__, Refused)
    except AnswerError as error:
        cause = error.__cause__
        if isinstance(cause, LLMError) and not isinstance(cause, BadReply | Refused):
            raise cause from None  # no fault of this question's answer
        log.info("%s: %s", asked.id, error)
        # The message may hold text of the server's or the model's, which may be a passage's.
        why = cause.kind if isinstance(cause, LLMError) else _BAD_CITATIONS
        return SavedAnswer(**about, error=why), isinstance(cause, Refused)
    saved = SavedAnswer(
        **about,
        answer=made.answer,
        covered=made.covered,
        citations=[SavedCitation(**c.model_dump()) for c in made.citations],
        passages=[
            SavedPassage(
                chunk_id=c.id, page_number=c.metadata["page_number"], text=text_hash(c.content)
            )
            for c in made.chunks_used
        ],
        latency_s=made.latency_s,
    )
    return saved, False


# --- Reading them again


def by_id(chunks: Iterable[Chunk]) -> dict[UUID, Chunk]:
    return {c.id: c for c in chunks}


def restore(saved: SavedAnswer, question: str, chunks: Mapping[UUID, Chunk]) -> QAResponse:
    """The answer as it was given, with its passages' text put back from the PDFs."""
    if saved.error is not None:
        raise ValueError(f"{saved.id} has no answer")
    if saved.question != question_hash(question):
        raise AnswersMismatch(f"{saved.id} was answered for another wording of the question")
    for passage in saved.passages:
        found = chunks.get(passage.chunk_id)
        if found is None or text_hash(found.content) != passage.text:
            raise AnswersMismatch(
                f"{saved.id} was answered from a passage that these PDFs do not have: the PDFs or "
                "the chunker changed since"
            )
    return QAResponse(
        query=question,
        answer=saved.answer,
        covered=saved.covered,
        citations=[
            Citation(**c.model_dump(), text_snippet=_snippet(chunks[c.chunk_id].content))
            for c in saved.citations
        ],
        chunks_used=[chunks[p.chunk_id] for p in saved.passages],
        latency_s=saved.latency_s or 0.0,
    )
