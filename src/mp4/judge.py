"""Score answers from 1 to 5 with a model, and check that model against the author's own scores.

Not every answer goes to the model. One that failed, or that declined a question the book does
answer, gets the lowest score by rule. Questions that the book does not answer have no such scores:
declining them is right and anything else is wrong.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal, NamedTuple
from uuid import UUID

from pydantic import BaseModel, Field

from .answers import REPEATS, AnswerFile, AnswersMismatch, SavedAnswer, restore
from .base import BaseLLM
from .files import save_json
from .llm import BadReply, LLMError, Refused
from .questions import BroadQuestion, copies
from .relevance import BAD_QUESTIONS, STAND_IN, _hash, _plain, question_fingerprint
from .schemas import Chunk, QAResponse

log = logging.getLogger(__name__)

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
PROMPT = PROMPTS / "answer_judge_v1.md"  # unless the settings name another
CRITERIA = ("relevance", "accuracy", "completeness", "citation_quality")
OVERALL = "overall"
TARGET = 4  # an average, or a score, has to be above it; exactly 4 is not
MIN_AGREEMENT = 0.80
MIN_UNCOVERED = 10  # questions the book does not answer, for their share to say anything
MIN_DECLINED = 0.90  # of the questions the book does not answer, every time they are asked
ATTEMPTS = 3  # at one answer, before it is left without scores
ASK_AGAIN = "Your previous reply was rejected: {problem}. Give all four scores and the reasons."
STAND_IN_JUDGE = "stand-in judge"
QUOTED_WORDS = 8  # reasons that share this many in a row with a cited passage are not kept
LEFT_OUT = "[left out: quotes the book]"

Score = Annotated[int, Field(strict=True, ge=1, le=5)]


class Scores(BaseModel):
    relevance: Score
    accuracy: Score
    completeness: Score
    citation_quality: Score

    def values(self) -> list[int]:
        return [getattr(self, name) for name in CRITERIA]


class _Reasons(BaseModel):
    reasons: str


class AnswerScore(Scores, _Reasons):
    """What the model returns: the reasons first, so that the scores follow from them."""


class ScoredAnswer(BaseModel):
    id: str
    source: Literal["model", "failed", "declined"]  # the last two are scored by rule
    score: AnswerScore
    made_from: dict[str, str]  # what the score depends on -> its fingerprint


class Averages(BaseModel):
    answers: int
    scored: int  # how many of them the means cover
    means: dict[str, float]  # each criterion, and all of them together
    above_target: dict[str, bool]


class ScoreFile(BaseModel):
    setup: str
    asked: Literal["tune", "held_out"]
    judge: str
    averages: Averages | None  # None while no answer has a score
    unscored: dict[str, str]  # question id -> why the model gave no scores
    scores: list[ScoredAnswer]


class ScoresMismatch(ValueError):
    """The output folder holds scores made from other inputs."""


# --- Asking the model


def _cited(response: QAResponse) -> dict[int, Chunk]:
    chunks = {c.id: c for c in response.chunks_used}
    return {
        c.number: chunks[c.chunk_id] for c in sorted(response.citations, key=lambda c: c.number)
    }


def build_prompt(response: QAResponse, question: BroadQuestion) -> str:
    """All that the model is shown, between tags that none of it can contain.

    Nothing here says which model or setup gave the answer.
    """
    parts = [
        ("question", {1: question.question}),
        ("reference-answer", {1: question.answer}),
        ("key-point", {n: p.text for n, p in enumerate(question.key_points, 1)}),
        ("answer", {1: response.answer}),
        ("passage", {n: c.content for n, c in _cited(response).items()}),
    ]
    code = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]
    blocks = [
        f'<{name}-{code} number="{n}">\n{text}\n</{name}-{code}>\n'
        for name, texts in parts
        for n, text in texts.items()
    ]
    return "\n".join([*blocks, "Score the answer."])


def score(
    response: QAResponse, question: BroadQuestion, llm: BaseLLM, prompt: Path = PROMPT
) -> AnswerScore:
    """The model's scores for an answer; LLMError if no attempt gives any."""
    if not response.covered:
        raise ValueError("an answer that declines the question is not scored by a model")
    system = prompt.read_text(encoding="utf-8")
    message = first = build_prompt(response, question)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            given = llm.structured(message, system, AnswerScore, temperature=0)
        except LLMError as error:
            if attempt == ATTEMPTS:
                raise
            log.info("%s: asked again, %s", question.id, error)
            # At temperature 0 the same message would get the same unreadable reply.
            if isinstance(error, BadReply):
                message = f"{first}\n\n{ASK_AGAIN.format(problem=error)}"
        else:
            return _without_quotes(given, response)
    raise AssertionError("unreachable")


def _without_quotes(given: AnswerScore, response: QAResponse) -> AnswerScore:
    """The scores, without reasons that quote: they are published, and the book's text is not."""
    passages = [_plain(c.content) for c in _cited(response).values()]
    if copies(_plain(given.reasons), passages, QUOTED_WORDS):
        return given.model_copy(update={"reasons": LEFT_OUT})
    return given


# --- A run and its files


def _same_model(one: str, other: str) -> bool:
    """Whether two names mean one model, with or without its publisher and its date."""

    def plain(name: str) -> str:
        name = re.split(r"[/\\]", name.strip().casefold())[-1]
        return re.sub(r"[-@]\d{4}-?\d\d-?\d\d$", "", name)

    return plain(one) == plain(other)


def refuse_judge(answers: AnswerFile, model: str) -> None:
    """Refuse a judge that would score its own answers, or that mixes real and stand-in work."""
    author = answers.made_from["model"]
    if _same_model(author, model):
        raise ValueError(f"{model} wrote these answers, so it cannot score them")
    if (author == STAND_IN) != (model == STAND_IN_JUDGE):
        made = "without a model" if author == STAND_IN else "by a model"
        raise ValueError(f"these answers were made {made}, unlike the scores asked for")


def _by_rule(saved: SavedAnswer) -> tuple[Literal["failed", "declined"], AnswerScore] | None:
    if saved.error is not None:
        source, reasons = "failed", "There is no answer."
    elif saved.declined:
        source, reasons = "declined", "The question was declined, and the book answers it."
    else:
        return None
    return source, AnswerScore(**dict.fromkeys(CRITERIA, 1), reasons=reasons)


def answer_hash(saved: SavedAnswer) -> str:
    return _hash(saved.model_dump(mode="json"))


def _made_from(
    saved: SavedAnswer,
    question: BroadQuestion,
    message: str,
    prompt: Path,
    model: str,
    base_url: str | None,
) -> dict[str, str]:
    return {
        "question": question_fingerprint(question),
        "answer": answer_hash(saved),
        "prompt": f"{prompt.name} {_hash(prompt.read_text(encoding='utf-8'))}",
        "message": _hash([message, ASK_AGAIN]),
        "reply": _hash(AnswerScore.model_json_schema()),
        "server": base_url or "OpenAI",
        "judge": model,
    }


def judge_all(
    answers: AnswerFile,
    questions: Sequence[BroadQuestion],
    chunks: Mapping[UUID, Chunk],
    llm: BaseLLM,
    *,
    path: Path,
    model: str,
    base_url: str | None,
    prompt: Path = PROMPT,
) -> ScoreFile:
    """Score every answer, saving to `path` after each one.

    The same call again continues a run that stopped and asks for the missing scores again. An
    answer that the model gives no scores for is listed with the kind of failure, in the file too.
    A service that fails stops the run, and so do several such answers next to each other.
    """
    refuse_judge(answers, model)
    if answers.asked == "not_covered":
        raise ValueError("questions that the book does not answer are not scored: use `declines`")
    pairs = _paired(answers, questions)
    # Put together first, so that nothing is asked if any of it does not fit.
    responses = {q.id: None if _by_rule(a) else restore(a, q.question, chunks) for a, q in pairs}
    inputs = {
        q.id: _made_from(
            a, q, build_prompt(r, q) if (r := responses[q.id]) else "", prompt, model, base_url
        )
        for a, q in pairs
    }
    done = _saved(path, inputs)
    unscored: dict[str, str] = {}

    def file() -> ScoreFile:
        scores = [done[q.id] for _, q in pairs if q.id in done]
        return ScoreFile(
            setup=answers.setup,
            asked=answers.asked,
            judge=model,
            averages=averages(scores, len(pairs)) if scores else None,
            unscored=unscored,
            scores=scores,
        )

    in_a_row = 0
    for saved, question in pairs:
        if question.id in done:
            in_a_row = 0  # a resume asks only for what is missing, which may lie far apart
            continue
        if ruled := _by_rule(saved):
            source, given = ruled
        else:
            try:
                source, given = "model", score(responses[question.id], question, llm, prompt)
            except (BadReply, Refused) as error:
                unscored[question.id] = error.kind
                save_json(path, file().model_dump(mode="json"))
                log.info("%s: no scores, %s", question.id, error)
                in_a_row += 1
                if in_a_row == BAD_QUESTIONS:
                    raise LLMError(
                        f"{BAD_QUESTIONS} answers in a row got no scores in {ATTEMPTS} attempts "
                        f"each. Without scores: {listed(unscored)}"
                    ) from error
                continue
            in_a_row = 0
        done[question.id] = ScoredAnswer(
            id=question.id, source=source, score=given, made_from=inputs[question.id]
        )
        save_json(path, file().model_dump(mode="json"))
        log.info("%s: scored", question.id)
    return file()


def listed(reasons: Mapping[str, str]) -> str:
    return "; ".join(f"{ident}: {why}" for ident, why in reasons.items())


def _paired(
    answers: AnswerFile, questions: Sequence[BroadQuestion]
) -> list[tuple[SavedAnswer, BroadQuestion]]:
    """Each question with its answer. One without would be missing from the averages unseen."""
    if wrong := [q.id for q in questions if q.half != answers.asked]:
        raise ValueError(f"not of the {answers.asked} half: {', '.join(wrong)}")
    given = {a.id: a for a in answers.answers}
    if missing := [q.id for q in questions if q.id not in given]:
        raise AnswersMismatch(f"no answer yet for {', '.join(missing)}: finish that run first")
    if extra := sorted(given.keys() - {q.id for q in questions}):
        raise AnswersMismatch(f"answers to other questions, among them {extra[0]}")
    return [(given[q.id], q) for q in questions]


def _saved(path: Path, inputs: dict[str, dict[str, str]]) -> dict[str, ScoredAnswer]:
    if not path.exists():
        return {}
    done = {s.id: s for s in load_scores(path).scores}
    for ident, scored in done.items():
        now = inputs.get(ident, {})
        changed = [k for k in now if scored.made_from.get(k) != now[k]]
        if changed or not now:
            raise ScoresMismatch(
                f"{path} has scores for {ident} made from another "
                f"{' and '.join(changed) or 'set of questions'}: write to another folder, or run "
                "it again as it was"
            )
    return done


def load_scores(path: Path) -> ScoreFile:
    return ScoreFile.model_validate_json(Path(path).read_bytes())


# --- What the scores come to


def _totals(scores: Collection[Scores]) -> tuple[dict[str, int], dict[str, int]]:
    """The sum for each criterion and for all four, and how many numbers are in each."""
    totals = {name: sum(getattr(s, name) for s in scores) for name in CRITERIA}
    counts = dict.fromkeys(CRITERIA, len(scores))
    totals[OVERALL], counts[OVERALL] = sum(totals.values()), len(CRITERIA) * len(scores)
    return totals, counts


def means(scores: Collection[Scores]) -> dict[str, float]:
    """The mean of each criterion and of all four."""
    totals, counts = _totals(scores)
    return {name: total / counts[name] for name, total in totals.items()}


def averages(scores: Sequence[ScoredAnswer], answers: int) -> Averages:
    """The means over those of the `answers` that have scores, and whether they pass."""
    given = [s.score for s in scores]
    totals, counts = _totals(given)
    return Averages(
        answers=answers,
        scored=len(scores),
        means=means(given),
        # Compared as whole numbers, so that rounding cannot lift exactly 4 above it.
        above_target={name: total > TARGET * counts[name] for name, total in totals.items()},
    )


def agreement(judge: Mapping[str, Scores], chad: Mapping[str, Scores]) -> dict:
    """How far two sets of scores for the same answers agree, by question id.

    For each criterion: the share of answers within 1 point, and the share where both scores are
    above 4 or neither is. Overall, the first is over every single score, and the second compares
    the mean of each answer's four scores.
    """
    if not judge or judge.keys() != chad.keys():
        raise ValueError("both must score the same answers, and at least one")
    pairs = [(judge[i].values(), chad[i].values()) for i in judge]
    shares = {}
    for at, name in enumerate(CRITERIA):
        column = [(a[at], b[at]) for a, b in pairs]
        shares[name] = {
            "within_1": sum(abs(a - b) <= 1 for a, b in column) / len(column),
            "same_side": sum((a > TARGET) == (b > TARGET) for a, b in column) / len(column),
        }
    singles = [(x, y) for a, b in pairs for x, y in zip(a, b, strict=True)]
    limit = TARGET * len(CRITERIA)
    shares[OVERALL] = {
        "within_1": sum(abs(x - y) <= 1 for x, y in singles) / len(singles),
        "same_side": sum((sum(a) > limit) == (sum(b) > limit) for a, b in pairs) / len(pairs),
    }
    passed = all(share >= MIN_AGREEMENT for each in shares.values() for share in each.values())
    return {"answers": len(pairs), "shares": shares, "passed": passed}


class Declines(NamedTuple):
    questions: int
    declined: int  # every time they were asked
    wrong: dict[str, str]  # question id -> what happened instead

    @property
    def passed(self) -> bool:
        enough = self.questions >= MIN_UNCOVERED
        return enough and self.declined >= MIN_DECLINED * self.questions


def declines(answers: AnswerFile) -> Declines:
    """How often the questions that the book does not answer were declined. A failure is not."""
    if answers.asked != "not_covered":
        raise ValueError("only for questions that the book does not answer")
    if len(answers.answers) != answers.expected:
        raise AnswersMismatch(
            f"only {len(answers.answers)} of {answers.expected} answers are there: finish that run "
            "first"
        )
    times = Counter(ident for ident, _ in {(a.id, a.repeat) for a in answers.answers})
    if short := [ident for ident, n in times.items() if n < REPEATS]:
        raise AnswersMismatch(f"{', '.join(short)} was not asked {REPEATS} times")
    wrong: dict[str, list[str]] = {}
    for a in answers.answers:
        if not a.declined:
            wrong.setdefault(a.id, []).append("failed" if a.error is not None else "answered")
    asked = {a.id for a in answers.answers}
    return Declines(
        questions=len(asked),
        declined=len(asked) - len(wrong),
        wrong={ident: ", ".join(what) for ident, what in wrong.items()},
    )
