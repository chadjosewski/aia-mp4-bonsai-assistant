"""Answer a question from retrieved passages, and check every citation before showing it."""

import re
import time
from pathlib import Path

from pydantic import BaseModel

from .base import BaseLLM
from .llm import LLMError
from .pipeline import Pipeline
from .schemas import Chunk, Citation, QAResponse, RetrievalResult

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "answer_v1.md"
NOTHING_FOUND = "No passage was found to answer this from."
_NOT_COVERED = "The passages found do not answer this question."
_SNIPPET = 200

# Code is left alone: `walls[0]` is an index, not a citation.
_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
# Anything in brackets that starts with a number is taken as an attempt to cite.
_MARKER = re.compile(r"\[\s*\d[\d\s,;\u2013\u2014-]*\]")
_WELL_FORMED = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


class DraftAnswer(BaseModel):
    answer: str
    covered: bool


class AnswerError(Exception):
    """No answer that can be shown; the message says why."""


def build_prompt(query: str, chunks: list[Chunk]) -> str:
    """The passages, numbered from 1 and fenced in tags, then the question."""
    # The text may come from anyone's PDF. With no "<" left in it, it cannot close its own tag
    # or open another.
    passages = "\n\n".join(
        f'<passage number="{n}">\n{c.content.replace("<", "\u2039")}\n</passage>'
        for n, c in enumerate(chunks, 1)
    )
    return f"{passages}\n\nQuestion: {query}"


def answer(query: str, pipeline: Pipeline, llm: BaseLLM) -> QAResponse:
    started = time.perf_counter()
    results = pipeline.retrieve(query)
    draft, cited = _ask(query, results, llm) if results else (None, [])
    if draft is None:
        text, covered = NOTHING_FOUND, False
    elif draft.covered:
        text, covered = draft.answer, True
    else:
        text, covered, cited = _without_markers(draft.answer) or _NOT_COVERED, False, []
    return QAResponse(
        query=query,
        answer=text,
        covered=covered,
        citations=[_citation(n, results[n - 1]) for n in cited],
        chunks_used=[r.chunk for r in results],
        latency_s=time.perf_counter() - started,
    )


def _ask(query: str, results: list[RetrievalResult], llm: BaseLLM) -> tuple[DraftAnswer, list[int]]:
    """A draft whose citations hold up, asking a second time if the first one's do not."""
    system = PROMPT.read_text(encoding="utf-8")
    prompt = first = build_prompt(query, [r.chunk for r in results])
    for _ in range(2):
        try:
            draft = llm.structured(prompt, system, DraftAnswer)
        except LLMError as error:
            raise AnswerError(str(error)) from error
        cited, problem = _check(draft, len(results))
        if problem is None:
            return draft, cited
        prompt = f"{first}\n\nYour previous reply was rejected: {problem}. Answer again."
    raise AnswerError(f"the model's citations could not be trusted, twice: {problem}")


def _check(draft: DraftAnswer, passages: int) -> tuple[list[int], str | None]:
    """The passage numbers cited, in order of first appearance, and what is wrong if anything."""
    prose = " ".join(_CODE.split(draft.answer)[::2])
    cited: dict[int, None] = {}  # an ordered set
    for marker in _MARKER.findall(prose):
        if not _WELL_FORMED.fullmatch(marker):
            return [], f"write citations as [1] or [1, 3], not {marker}"
        for number in map(int, re.findall(r"\d+", marker)):
            if not 1 <= number <= passages:
                return [], f"there is no passage [{number}]; they run from [1] to [{passages}]"
            cited[number] = None
    if draft.covered and not cited:
        return [], "the answer says it is covered but cites no passage"
    return list(cited), None


def _without_markers(text: str) -> str:
    parts = _CODE.split(text)
    parts[::2] = [re.sub(rf"[ \t]*{_MARKER.pattern}", "", part) for part in parts[::2]]
    return "".join(parts).strip()


def _citation(number: int, result: RetrievalResult) -> Citation:
    chunk = result.chunk
    return Citation(
        number=number,
        chunk_id=chunk.id,
        source=chunk.metadata["source"],
        page_number=chunk.metadata["page_number"],
        text_snippet=_snippet(chunk.content),
        relevance_score=result.score,
    )


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _SNIPPET:
        return text
    head = text[: _SNIPPET + 1]
    cut = head.rsplit(" ", 1)[0] if " " in head else head[:_SNIPPET]
    return cut + "\u2026"
