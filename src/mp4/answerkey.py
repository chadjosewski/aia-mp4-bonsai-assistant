"""New answer keys for questions that exist already.

The model that writes a question also drafts its key, and drafts too much: an answer that says more
than its key points, and quotes that say less. A rewritten key replaces it. Its reference answer is
the key points joined, so the two cannot differ, and the checks on a new question apply again.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from .curate import Section
from .files import save_json
from .questions import (
    CORE_POINTS,
    FILES,
    RECORD,
    BroadQuestion,
    KeyPoint,
    check,
    exact_quote,
    load_questions,
    section_texts,
)

RULES = Path(__file__).resolve().parents[2] / "prompts" / "answer_key_rules_v2.md"


class AnswerKey(BaseModel):
    id: str
    question: str  # as it was, or changed because the book cannot answer it as it was
    key_points: list[KeyPoint]


def problems(error: ValidationError) -> str:
    """What is wrong with a file, without its words: they can be those of a held-out question."""
    return "; ".join(
        f"{'.'.join(map(str, e['loc']))}: {e['type']}" for e in error.errors(include_input=False)
    )


def load_keys(paths: list[Path]) -> list[AnswerKey]:
    keys = [k for p in paths for k in TypeAdapter(list[AnswerKey]).validate_json(p.read_bytes())]
    if twice := sorted({k.id for k in keys if sum(k.id == other.id for other in keys) > 1}):
        raise ValueError(f"more than one key for {', '.join(twice)}")
    return keys


def apply_keys(
    keys: list[AnswerKey], folder: Path, approved: list[Section]
) -> tuple[list[BroadQuestion], dict[str, str]]:
    """(the questions with their new keys, why others cannot be used by question id).

    The reasons name no words of a question: half of them are held out.
    """
    old = {q.id: q for half in FILES for q in load_questions(folder, half)}
    seeds = json.loads((folder / RECORD).read_text(encoding="utf-8"))["seeds"]
    texts, sections = section_texts(approved), {s.id: s for s in approved}
    made, wrong = [], {}
    for key in keys:
        if key.id not in old:
            wrong[key.id] = "no such question"
            continue
        points = [
            p.model_copy(
                update={
                    "text": p.text.strip(),
                    "quote": exact_quote(p.quote, texts.get(p.section_id, "")) or p.quote.strip(),
                }
            )
            for p in key.key_points
        ]
        question = BroadQuestion(
            id=key.id,
            question=key.question.strip(),
            answer=" ".join(p.text for p in points),
            key_points=points,
            half=old[key.id].half,
        )
        cited = [sections[i] for i in dict.fromkeys(p.section_id for p in points) if i in sections]
        reason = check(question, cited, texts)
        if reason is None and seeds[key.id] not in {p.section_id for p in points}:
            reason = "seed_not_used"
        if reason is None and any(p.text[-1] not in ".!?" for p in points):
            reason = "point_is_no_sentence"  # joined, two of them would run together
        if reason:
            wrong[key.id] = reason
        else:
            made.append(question)
    return sorted(made, key=lambda q: q.id), wrong


def save(questions: list[BroadQuestion], folder: Path, out: Path) -> None:
    """Both halves, and the record of the first run with what was done since."""
    record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
    if missing := sorted(set(record["seeds"]) - {q.id for q in questions}):
        raise ValueError(f"no new key for {len(missing)} questions, {missing[0]} the first")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty: write to a new folder")
    record.pop("core_points", None)  # they were chosen among the points that these replace
    old = {q.id: q.question for half in FILES for q in load_questions(folder, half)}
    record["answer_keys"] = {
        "rules": f"{RULES.name} {hashlib.sha256(RULES.read_bytes()).hexdigest()}",
        "from": folder.name,
        "questions_changed": [q.id for q in questions if q.question != old[q.id]],
    }
    for half, name in FILES.items():
        save_json(out / name, [q.model_dump() for q in questions if q.half == half])
    save_json(out / RECORD, record)


class Core(BaseModel):
    id: str
    core: list[int] = Field(min_length=CORE_POINTS, max_length=CORE_POINTS)  # numbers from 1


def mark_core(folder: Path, picks: list[Core], out: Path) -> None:
    """Save the questions of `folder` in `out` with these key points core and the others not.

    Every question needs a pick. The points and the answers stay as they are.
    """
    chosen = {p.id: set(p.core) for p in picks}
    halves = {half: load_questions(folder, half) for half in FILES}
    ids = [q.id for questions in halves.values() for q in questions]
    if len(chosen) != len(picks) or sorted(chosen) != sorted(ids):
        raise ValueError("the picks are not one for each question")
    for question in (q for questions in halves.values() for q in questions):
        numbers = chosen[question.id]
        if len(numbers) != CORE_POINTS or not numbers <= set(
            range(1, len(question.key_points) + 1)
        ):
            raise ValueError(f"{question.id} has no such {CORE_POINTS} points")
        for n, point in enumerate(question.key_points, 1):
            point.core = n in numbers
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty: write to a new folder")
    record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
    record["core_points"] = {"each": CORE_POINTS, "from": folder.name}
    for half, name in FILES.items():
        save_json(out / name, [q.model_dump() for q in halves[half]])
    save_json(out / RECORD, record)
