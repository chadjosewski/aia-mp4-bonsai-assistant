"""Broad questions whose answers need several sections of the book, and the checks on them.

The book is divided into as many strata as there are questions, and one section of each is the
seed of its question. The model sees the seed with eleven related sections and writes a question,
an answer and key points, each with an exact quote. Whether that is usable is decided in code and
not left to the prompt, and every rejected draft is counted.

A run saves as it goes, so one that stops can be continued without paying for anything twice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, TypeAdapter

from .base import BaseEmbedder, BaseLLM
from .curate import Review, Section
from .files import save_json
from .llm import BadReply, LLMError, _estimate_tokens
from .render import reader_text
from .retrieval import BM25Retriever
from .schemas import Chunk, stable_id

log = logging.getLogger(__name__)

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "questions_v3.md"
KEY_POINTS = range(3, 7)
QUOTE_WORDS = range(5, 41)
QUOTE_SECTIONS = (
    3  # every passage that holds a quote counts as relevant, so stock phrases will not do
)
COPIED_WORDS = 6  # a question sharing this many words in a row gives itself away to BM25
BAD_REPLIES = 5  # this many in a row are the service's fault and not the sections'
MAX_REJECTED = 100  # in all runs together: a prompt that keeps failing would spend the whole cap
NEAREST, FROM_CHAPTER = 4, 3
CHARS_PER_TOKEN = 4  # rough, for English prose

Half = Literal["tune", "held_out"]
FILES: dict[str, str] = {"tune": "tune.json", "held_out": "held_out.json"}
RECORD = "run.json"


class KeyPoint(BaseModel):
    text: str
    section_id: str
    quote: str


class BroadQuestion(BaseModel):
    id: str
    question: str
    answer: str
    key_points: list[KeyPoint]
    half: Half


class DraftPoint(BaseModel):
    text: str
    section: int
    quote: str


class Draft(BaseModel):
    """What the model returns. Limits are left to `check`: a reply that breaks one here would be
    asked for again, unseen and at full price."""

    question: str
    answer: str
    key_points: list[DraftPoint]


class RunMismatch(ValueError):
    """The output folder holds questions made with other settings."""


class TooManyRejected(Exception):
    """So many drafts were rejected that the prompt or the model needs a look before going on."""


# --- Checks

_SOURCE = r"(?:section|passage|text|chunk|excerpt|paragraph|document|chapter)s?"
_POINTS_AT_SOURCE = re.compile(
    rf"\b(?:this|these|(?:the\s+)?(?:above|given|following|provided|supplied))\s+{_SOURCE}\b"
    r"|\bthe\s+(?:passage|excerpt|chunk)s?\s+(?:above|below|given|provided)\b"
    r"|\b(?:section|passage)s?\s+\d+\b",  # the numbers the model was shown
    re.IGNORECASE,
)
# What may stand between a quote and the space or dash that ends its first or last word. Anything
# else belongs to the word: without it "40" would pass as a quote of "40²", "-40" or "40°C".
_AROUND_A_QUOTE = re.compile(r"""[.,;:!?…()\[\]{}"'“”‘’]*""")


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def _same(question: str) -> str:
    return _collapse(question).casefold()


def quote_positions(quote: str, text: str) -> Iterator[int]:
    """Where `text` holds these exact words, whole. Both must have their spaces collapsed."""
    at = text.find(quote) if quote else -1
    while at >= 0:
        before = re.split(r"[\s—]", text[:at])[-1]
        after = re.split(r"[\s—]", text[at + len(quote) :], maxsplit=1)[0]
        if _AROUND_A_QUOTE.fullmatch(before) and _AROUND_A_QUOTE.fullmatch(after):
            yield at
        at = text.find(quote, at + 1)


def is_quoted(quote: str, text: str) -> bool:
    return next(quote_positions(quote, text), None) is not None


def copies(text: str, texts: Iterable[str], run: int) -> bool:
    """Whether `text` shares `run` words in a row with any of `texts`."""
    words = _words(text)
    runs = [f" {' '.join(words[i : i + run])} " for i in range(len(words) - run + 1)]
    if not runs:
        return False
    spaced = [f" {' '.join(_words(text))} " for text in texts]
    return any(shared in text for shared in runs for text in spaced)


def section_texts(sections: Iterable[Section]) -> dict[str, str]:
    """Each section's text as a reader sees it, with its spaces collapsed, by section id."""
    return {s.id: _collapse(reader_text(s.text)) for s in sections}


def check(
    q: BroadQuestion, sections: list[Section], texts: dict[str, str] | None = None
) -> str | None:
    """Why the question cannot be used, or None if it can.

    `sections` are the ones offered. `texts` is `section_texts` of all that can be searched, the
    offered ones among them; without it only the offered ones are counted.
    """
    texts = section_texts(sections) if texts is None else texts
    offered = {s.id for s in sections}
    if not all(t.strip() for t in (q.question, q.answer, *(p.text for p in q.key_points))):
        return "blank_text"
    if len(q.key_points) not in KEY_POINTS:
        return "key_point_count"
    if len({p.section_id for p in q.key_points}) < len(q.key_points):
        return "section_used_twice"
    if any(p.section_id not in offered for p in q.key_points):
        return "unknown_section"
    for point in q.key_points:
        quote = _collapse(point.quote)
        if len(quote.split()) not in QUOTE_WORDS:
            return "quote_length"
        if not is_quoted(quote, texts[point.section_id]):
            return "quote_not_in_section"
        if sum(is_quoted(quote, text) for text in texts.values()) > QUOTE_SECTIONS:
            return "quote_in_many_sections"
    if _POINTS_AT_SOURCE.search(q.question):
        return "refers_to_its_source"
    if copies(q.question, [texts[s.id] for s in sections], COPIED_WORDS):
        return "copies_the_book"
    return None


# --- Which sections each question starts from


def usable_sections(
    approved: list[Section], reviews: dict[str, Review], skip_contradictions: bool = True
) -> tuple[list[Section], list[Section]]:
    """(usable, left out). A section that contradicts another may give a wrong answer."""
    left_out = [
        s
        for s in approved
        if skip_contradictions and s.id in reviews and reviews[s.id].flag == "contradiction"
    ]
    gone = {s.id for s in left_out}
    return [s for s in approved if s.id not in gone], left_out


class Stratum(NamedTuple):
    id: str  # also the id of its question
    half: Half
    place: str  # the chapters or Reference pages it spans
    usable: int
    seeds: list[Section]  # every usable section, in the order to try them


def plan(sections: list[Section], usable: list[Section], n: int, seed: int) -> list[Stratum]:
    """Equal runs of the book's chapters and Reference, with a half and the seeds for each.

    Cut from all the sections, usable or not. Cut from the usable ones, a part of the book with
    none would vanish unseen into its neighbours.
    """
    pool = [s for s in sections if s.kind in ("chapter", "reference")]
    if not 1 <= n <= len(pool):
        raise ValueError(f"the number of questions must be between 1 and {len(pool)}, not {n}")
    halves: list[Half] = []
    draw = random.Random(f"{seed}/halves")
    while len(halves) < n:  # one of each in every two neighbours
        halves += draw.sample(["tune", "held_out"], 2)
    allowed = {s.id for s in usable}
    strata = []
    for i in range(n):
        members = pool[i * len(pool) // n : (i + 1) * len(pool) // n]
        first, last = members[0].chapter, members[-1].chapter
        candidates = [s for s in members if s.id in allowed]
        strata.append(
            Stratum(
                id=f"q{i + 1:03}",
                half=halves[i],
                place=first if first == last else f"{first} to {last}",
                usable=len(candidates),
                seeds=random.Random(f"{seed}/{i}").sample(candidates, len(candidates)),
            )
        )
    return strata


def _place(section: Section) -> str:
    return " › ".join(section.heading_path)


class Related:
    """Finds the sections to offer beside a seed."""

    def __init__(self, sections: list[Section], embed: Callable[[list[str]], np.ndarray]):
        self.sections = sections
        self._texts = [f"{_place(s)}\n{reader_text(s.text)}" for s in sections]
        self._vectors = embed(self._texts)
        self._bm25 = BM25Retriever(
            [
                Chunk(id=stable_id(s.id), content=text, metadata={})
                for s, text in zip(sections, self._texts, strict=True)
            ]
        )
        self._at = {s.id: i for i, s in enumerate(sections)}

    def offer(self, seed: Section) -> list[Section]:
        """The seed, the 4 nearest by BM25, the next 4 by vectors, and 3 from its chapter.

        A chapter with too few others is topped up from its part of the book.
        """
        at = self._at[seed.id]
        chosen = [at]
        for scores in (self._bm25.scores(self._texts[at]), self._vectors @ self._vectors[at]):
            ranked = np.argsort(-scores, kind="stable").tolist()
            chosen += [i for i in ranked if i not in chosen][:NEAREST]
        around = [i for i, s in enumerate(self.sections) if s.part == seed.part and i not in chosen]
        around.sort(key=lambda i: (self.sections[i].page != seed.page, abs(i - at)))
        return [self.sections[i] for i in chosen + around[:FROM_CHAPTER]]


# --- Asking the model


def build_prompt(offered: list[Section]) -> str:
    """The sections, numbered from 1, each between tags that its text cannot contain.

    The text is what a reader of the PDFs sees, because that is what the search finds and what a
    quote has to match. Nothing in it is replaced to make it safe: the name of the tag comes from
    the text itself, so no text can be written to hold it.
    """
    bodies = [f"Place: {_place(s)}\nText:\n{reader_text(s.text)}" for s in offered]
    tag = f"section-{hashlib.sha256('\0'.join(bodies).encode()).hexdigest()[:12]}"
    blocks = [f'<{tag} number="{n}">\n{body}\n</{tag}>\n' for n, body in enumerate(bodies, 1)]
    return "\n".join([*blocks, "Write one question that starts from section 1."])


def _question(draft: Draft, stratum: Stratum, offered: list[Section]) -> BroadQuestion:
    ids = {n: s.id for n, s in enumerate(offered, 1)}
    return BroadQuestion(
        id=stratum.id,
        question=draft.question.strip(),
        answer=draft.answer.strip(),
        key_points=[
            KeyPoint(
                text=p.text.strip(),
                section_id=ids.get(p.section, f"section {p.section}, which was not offered"),
                quote=p.quote.strip(),
            )
            for p in draft.key_points
        ],
        half=stratum.half,
    )


class Estimate(NamedTuple):
    calls: int  # one for each question
    tokens: int  # their input, roughly


def estimate(
    sections: list[Section],
    n: int = 100,
    seed: int = 41,
    *,
    usable: list[Section] | None = None,
    embedder: BaseEmbedder,
) -> Estimate:
    """What a run from the start would send if no draft were rejected. Makes no call."""
    usable = sections if usable is None else usable
    system = PROMPT.read_text(encoding="utf-8")
    related = Related(usable, embedder.embed)
    sizes = [
        _estimate_tokens(
            {
                "messages": [system, build_prompt(related.offer(stratum.seeds[0]))],
                "response_format": Draft.model_json_schema(),
            }
        )
        for stratum in plan(sections, usable, n, seed)
        if stratum.seeds
    ]
    return Estimate(len(sizes), sum(sizes) // CHARS_PER_TOKEN)


# --- A run and its files


class Result(NamedTuple):
    questions: list[BroadQuestion]
    rejected: Counter[str]  # reason -> drafts
    unfilled: list[str]  # the strata without a question, and why


class _Run:
    """The output folder: a file for each half, and a record of the settings and the seeds."""

    def __init__(self, out: Path, settings: dict, strata: list[Stratum]):
        self.out, self.settings, self.strata = Path(out), settings, strata
        self.questions: dict[str, BroadQuestion] = {}
        self.rejected: list[dict] = []  # question id, seed, reason, detail
        record = self.out / RECORD
        if record.exists():
            earlier = json.loads(record.read_text(encoding="utf-8"))
            before = earlier["settings"]
            if changed := [k for k in settings if before.get(k) != settings[k]]:
                raise RunMismatch(
                    f"{self.out} holds a run with other settings ({', '.join(changed)}): "
                    "write to another folder, or run it again as it was"
                )
            self.rejected = earlier["rejected"]
            for half, name in FILES.items():
                if (self.out / name).exists():
                    self.questions |= {q.id: q for q in load_questions(self.out, half)}
        elif found := [name for name in FILES.values() if (self.out / name).exists()]:
            raise RunMismatch(f"{self.out} has {found[0]} but no {RECORD} to say how it was made")

    def untried(self, stratum: Stratum) -> Iterator[Section]:
        if stratum.id in self.questions:
            return
        tried = self._tried(stratum)
        yield from (s for s in stratum.seeds if s.id not in tried)

    def _tried(self, stratum: Stratum) -> set[str]:
        return {
            r["seed"] for r in self.rejected if r["id"] == stratum.id and not r.get("try_again")
        }

    def reject(self, stratum: Stratum, seed: Section, reason: str, detail: str = "") -> None:
        self.rejected.append(
            {"id": stratum.id, "seed": seed.id, "reason": reason, "detail": detail}
        )
        self.save_record()
        log.info("%s: rejected (%s), seed %s", stratum.id, detail or reason, seed.id)

    def try_last_again(self, count: int) -> None:
        """Keep the last rejections in the count, but let a later run use their seeds."""
        for rejection in self.rejected[-count:]:
            rejection["try_again"] = True
        self.save_record()

    def repeats(self, question: BroadQuestion) -> bool:
        asked = {_same(q.question) for q in self.questions.values()}
        return _same(question.question) in asked

    def accept(self, question: BroadQuestion) -> None:
        self.questions[question.id] = question
        half = [q for q in self.questions.values() if q.half == question.half]
        save_json(
            self.out / FILES[question.half],
            [q.model_dump() for q in sorted(half, key=lambda q: q.id)],
        )
        self.save_record()

    def save_record(self) -> None:
        # A question's seed is the first that was not rejected. Worked out rather than saved with
        # the question, so that a run stopped between two files cannot leave them at odds.
        seeds = {
            s.id: next(seed.id for seed in s.seeds if seed.id not in self._tried(s))
            for s in self.strata
            if s.id in self.questions
        }
        save_json(
            self.out / RECORD,
            {"settings": self.settings, "seeds": seeds, "rejected": self.rejected},
        )


def _reasons(rejected: list[dict]) -> str:
    counts = Counter(r["reason"] for r in rejected)
    return ", ".join(f"{reason}: {count}" for reason, count in counts.most_common())


def _fingerprint(sections: list[Section], usable: list[Section], texts: dict[str, str]) -> str:
    # The text as shown, so that a change in how it is converted counts as a change too.
    shown = [[s.id, s.heading_path, reader_text(s.text)] for s in usable]
    read = [[s.id for s in sections], shown, texts]
    return hashlib.sha256(json.dumps(read).encode()).hexdigest()


def generate(
    sections: list[Section],
    llm: BaseLLM,
    n: int = 100,
    seed: int = 41,
    *,
    usable: list[Section] | None = None,
    approved: list[Section] | None = None,
    embedder: BaseEmbedder,
    out: Path,
    model: str,
    base_url: str | None,
    max_rejected: int = MAX_REJECTED,
) -> Result:
    """Ask for one question per stratum, saving each to `out` as it is accepted.

    `sections` is the whole book, `approved` what is in the PDFs and `usable` what may be shown,
    both by default all of it. `model` and `base_url` say what `llm` calls. A reply that
    cannot be read is one more rejected draft. The usage cap, a failing service, or too many such
    replies in a row stop the run; the same call again continues it. So do `max_rejected` rejected
    drafts, earlier runs included, and then only a higher limit continues it.
    """
    usable = sections if usable is None else usable
    texts = section_texts(sections if approved is None else approved)
    if any(s.id not in texts for s in usable):
        raise ValueError("a section that may be shown is not an approved one")
    strata = plan(sections, usable, n, seed)
    system = PROMPT.read_text(encoding="utf-8")
    run = _Run(
        out,
        {
            "n": n,
            "seed": seed,
            "model": model,
            "embedder": embedder.name,
            "prompt": f"{PROMPT.name} {hashlib.sha256(system.encode()).hexdigest()}",
            # The words around the sections are part of what is asked, wherever they come from.
            "message": hashlib.sha256(build_prompt(usable[:2]).encode()).hexdigest(),
            "reply": hashlib.sha256(json.dumps(Draft.model_json_schema()).encode()).hexdigest(),
            "server": base_url or "OpenAI",
            "quote_sections": QUOTE_SECTIONS,
            "sections": _fingerprint(sections, usable, texts),
        },
        strata,
    )
    run.save_record()  # also puts right a record that a stopped run left behind its questions
    related = Related(usable, embedder.embed)
    bad_replies = 0  # in a row
    for stratum in strata:
        for start in run.untried(stratum):
            if len(run.rejected) >= max_rejected:
                raise TooManyRejected(
                    f"{len(run.rejected)} drafts were rejected in all, and the limit is "
                    f"{max_rejected} ({_reasons(run.rejected)})"
                )
            offered = related.offer(start)
            try:
                draft = llm.structured(build_prompt(offered), system, Draft)
            except BadReply as error:
                run.reject(stratum, start, "unusable_reply", str(error))
                bad_replies += 1
                if bad_replies == BAD_REPLIES:
                    run.try_last_again(BAD_REPLIES)
                    raise LLMError(
                        f"{BAD_REPLIES} replies in a row could not be used, the last because "
                        f"{error}"
                    ) from error
                continue
            bad_replies = 0
            question = _question(draft, stratum, offered)
            reason = check(question, offered, texts)
            if reason is None and start.id not in {p.section_id for p in question.key_points}:
                reason = "seed_not_used"
            if reason is None and run.repeats(question):
                reason = "repeats_a_question"
            if reason is None:
                run.accept(question)
                log.info("%s: accepted", stratum.id)
                break
            run.reject(stratum, start, reason)
    return Result(
        questions=sorted(run.questions.values(), key=lambda q: q.id),
        rejected=Counter(r["reason"] for r in run.rejected),
        unfilled=[
            f"{s.id} ({s.place}): "
            + (f"all {len(s.seeds)} usable sections were tried" if s.seeds else "no usable section")
            for s in strata
            if s.id not in run.questions
        ],
    )


def load_questions(dir: Path, half: Half = "tune") -> list[BroadQuestion]:
    """The tuning questions, or the held-out ones when asked for by name."""
    if half not in FILES:
        raise ValueError(f"no half is named {half!r}: use {' or '.join(FILES)}")
    path = Path(dir) / FILES[half]
    questions = TypeAdapter(list[BroadQuestion]).validate_json(path.read_bytes())
    if any(q.half != half for q in questions):
        raise ValueError(f"{path} holds questions that are not of the {half} half")
    return questions


# --- Single-fact questions from the earlier project


class SingleFact(BaseModel):
    question: str
    answer: str
    quote: str
    section_ids: list[str]  # every section that holds the quote


class SingleFacts(NamedTuple):
    kept: list[SingleFact]
    total: int  # the items read, kept or not


def load_single_facts(
    run: Path, sections: list[Section], half: Literal["tune", "heldout"] = "heldout"
) -> SingleFacts:
    """The earlier run's questions whose quote the sections still hold word for word.

    Those quotes were taken from a PDF, so they are matched against the text as a reader sees it.
    """
    found = sorted((Path(run) / "qa").glob("*.json"))
    if not found:
        raise FileNotFoundError(f"no question files in {Path(run) / 'qa'}")
    texts = [(s.id, _collapse(reader_text(s.text))) for s in sections]
    kept, total = [], 0
    for path in found:
        for item in json.loads(path.read_text(encoding="utf-8"))["items"]:
            about = item["metadata"]
            if about["half"] != half:
                continue
            total += 1
            quote = _collapse(about["evidence"])
            if holding := [ident for ident, text in texts if is_quoted(quote, text)]:
                kept.append(
                    SingleFact(
                        question=item["question"],
                        answer=about["answer"],
                        quote=quote,
                        section_ids=holding,
                    )
                )
    return SingleFacts(kept, total)
