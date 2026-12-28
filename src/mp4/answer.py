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
_SQUARE = str.maketrans("【】", "[]")

_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
# A bracket that opens with a number, "passage" or "source" is taken as an attempt to cite.
_MARKER = re.compile(
    r"[\[【]\s*(?:(?:passages?|sources?)\s*[#.:]?\s*)?\d[^\[\]【】]*[\]】]", re.IGNORECASE
)
_SPAN = r"\d+(?:\s*[-\u2013\u2014]\s*\d+)?"  # a number, or a range of them
_PLAIN = re.compile(rf"[\[【]\s*{_SPAN}(?:\s*,\s*{_SPAN})*\s*[\]】]")
_ONLY_MARKERS = re.compile(rf"(?:{_MARKER.pattern}[\s,;]*)+", re.IGNORECASE)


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
    """Answer from the pipeline's passages, or say that they do not cover the question.

    One question can cost up to four hosted calls: a second attempt when the citations do not
    hold up, and within each attempt one retry by the client for a reply in the wrong form.
    """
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
        answer=text.translate(_SQUARE),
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


def _cites(part: str, index: int) -> list[str]:
    """The citation attempts in one part of an answer split by `_CODE`; odd parts are code.

    Code counts only when a span holds nothing but brackets, so that `x[1]` is an index. A lone
    `[0]` in code is an index too, and `[0-9]` is a pattern anywhere: no passage is numbered 0.
    """
    in_code = index % 2 == 1
    if in_code:
        inner = re.sub(r"\A[\w+-]*\n", "", part.strip("`")).strip()  # less a fence's language
        if not _ONLY_MARKERS.fullmatch(inner):
            return []
    return [
        m
        for m in _MARKER.findall(part)
        if m != "[0-9]" and not (in_code and re.match(r"\[\s*0", m))
    ]


def _check(draft: DraftAnswer, passages: int) -> tuple[list[int], str | None]:
    """The passage numbers cited, in order of first appearance, and what is wrong if anything."""
    cited: dict[int, None] = {}  # an ordered set
    for index, part in enumerate(_CODE.split(draft.answer)):
        for marker in _cites(part, index):
            shown = marker.translate(_SQUARE)
            if not _PLAIN.fullmatch(marker):
                return [], (
                    f"write citations as [1] or [1, 3], not {shown} (if it is not a citation, "
                    "put it between backticks with the words around it)"
                )
            for span in re.findall(_SPAN, marker):
                ends = [int(n) for n in re.findall(r"\d+", span)]
                first, last = ends[0], ends[-1]
                if not 1 <= first <= last <= passages:
                    return [], f"{shown} names no passage; they run from [1] to [{passages}]"
                cited.update(dict.fromkeys(range(first, last + 1)))
    if draft.covered and not cited:
        return [], "the answer says it is covered but cites no passage"
    return list(cited), None


def _without_markers(text: str) -> str:
    parts = _CODE.split(text)
    for index, part in enumerate(parts):
        found = _cites(part, index)
        if found and index % 2:
            parts[index] = "\0"  # the whole span was a citation
        else:
            for marker in found:
                part = part.replace(marker, "\0")
            parts[index] = part
    return re.sub(r"(?:[ \t]*\0)+", "", "".join(parts)).strip()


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
