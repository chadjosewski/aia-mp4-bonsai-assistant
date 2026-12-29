"""Make the broad questions from a curated corpus folder, one half in each of two files.

uv run python scripts/make_questions.py <corpus> -o data/questions/ [--fake | --paid] [--n 100]
    [--limit 10]

The folder holds sections.jsonl, agent-verdicts.jsonl and review/*.xlsx. Reading the workbook needs
the `pdf` extra. Without --fake or --paid nothing is made: it prints what a paid run would send.
With --limit only the first questions are made, for a small trial. The same command without it
continues from there.
Rejected drafts are saved in rejected.jsonl in the output folder: in full for the tuning half, and
of the held-out half only the reason and the seed.
"""

import argparse
import logging
import re
import statistics
import sys
from pathlib import Path

from mp4.base import BaseEmbedder, BaseLLM
from mp4.config import load_settings
from mp4.embedding import EmbeddingCache, HashEmbedder, STEmbedder
from mp4.llm import CapReached, LLMError, MeterError, MissingKey, OpenAILLM, UsageMeter
from mp4.questions import (
    EARLY_DRAFTS,
    EARLY_SHARE,
    MAX_REJECTED,
    QUOTE_SECTIONS,
    MostlyRejected,
    TooManyRejected,
    estimate,
    generate,
    is_quoted,
    plan,
    section_texts,
    usable_sections,
)
from mp4.render import approved, read_corpus

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "baseline.yaml"
USAGE_FILE = ROOT / "results" / "usage.json"  # the running total that the cap is checked against
CACHE = ROOT / "cache" / "embeddings"
NEIGHBOUR_MODEL = "all-mpnet-base-v2"
SEED = 41
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")  # not all for every model

# The model gave out, but what was accepted is saved and the run can go on.
_STOPPED = (CapReached, LLMError, MeterError)


class _Cached(BaseEmbedder):
    """The model behind a cache on disk, so that continuing a run does not embed the book again."""

    def __init__(self, model: BaseEmbedder):
        self.name, self.dim, self._model = model.name, model.dim, model

    def embed(self, texts):
        return EmbeddingCache(CACHE).embed(self._model, texts)


class _StandIn(BaseLLM):
    """Writes a question that asks nothing, with real quotes, to try a run without a model."""

    def __init__(self, texts: dict[str, str]):
        self._texts = texts.values()

    def generate(self, prompt, system_prompt, temperature=None):
        raise NotImplementedError

    def _quote(self, text: str) -> str:
        """The first 8 words in a row that few enough sections hold, or else the first 8."""
        words = text.split()
        runs = [" ".join(words[i : i + 8]) for i in range(max(len(words) - 7, 1))]
        few = (r for r in runs if sum(is_quoted(r, t) for t in self._texts) <= QUOTE_SECTIONS)
        return next(few, runs[0])

    def structured(self, prompt, system_prompt, response_model, temperature=None):
        texts = re.findall(r"^Text:\n(.*?)\n</section-", prompt, re.DOTALL | re.MULTILINE)
        return response_model.model_validate(
            {
                "question": f"Which stand-in question is {prompt[1:21]}?",  # differs for each
                "subject": "What stands in for a subject.",
                "plan": [{"section": n, "adds": "A stand-in part."} for n in (1, 2, 3)],
                "answer": "One made without a model.",
                "key_points": [
                    {"text": "A stand-in point.", "section": n, "quote": self._quote(t)}
                    for n, t in enumerate(texts[:3], 1)
                ],
            }
        )


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        required=True,
        help="folder for the questions, kept out of git. Rejected drafts are saved there in full "
        "in rejected.jsonl, but of the held-out half only the reason and the seed",
    )
    parser.add_argument("--n", type=int, default=100, help="how many questions (default 100)")
    parser.add_argument("--review", type=Path, help="the review workbook")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings YAML")
    parser.add_argument(
        "--include-contradictions",
        action="store_true",
        help="also use sections flagged as contradicting another, once the book is fixed",
    )
    parser.add_argument(
        "--max-rejected",
        type=int,
        default=MAX_REJECTED,
        help=f"stop once this many drafts are rejected, resumes included (default {MAX_REJECTED})",
    )
    parser.add_argument(
        "--no-early-stop",
        action="store_true",
        help=f"go on even if more than {EARLY_SHARE:.0%} of at least {EARLY_DRAFTS} drafts "
        "are rejected".replace("%", "%%"),
    )
    parser.add_argument(
        "--limit", type=int, help="make only the first so many of the --n questions, then stop"
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=EFFORTS,
        default="medium",
        help="how much the model reasons before it writes, sent to OpenAI only (default medium)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="stand-in questions, without a model")
    mode.add_argument("--paid", action="store_true", help="call the model in the settings")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("mp4.questions").setLevel(logging.INFO)
    # Instructor logs each failed call; the failure is already reported here.
    logging.getLogger("instructor").setLevel(logging.CRITICAL)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a redirected Windows stream is not UTF-8
            stream.reconfigure(errors="replace")
    try:
        return _run(args)
    except MissingKey as error:
        print(f"Error: {error}", file=sys.stderr)
    except _STOPPED as error:
        print(
            f"Stopped: {error}\nWhat was accepted is saved in {args.out}. "
            "The same command continues from there.",
            file=sys.stderr,
        )
    except TooManyRejected as error:
        way = "--no-early-stop" if isinstance(error, MostlyRejected) else "a higher --max-rejected"
        print(
            f"Stopped: {error}\nWhat was accepted is saved in {args.out}. "
            f"Look at the reasons first. The same command with {way} continues.",
            file=sys.stderr,
        )
    except ModuleNotFoundError as error:
        print(f"Error: {error}. Run `uv sync --extra pdf`.", file=sys.stderr)
    except (OSError, ValueError) as error:  # RunMismatch is a ValueError
        print(f"Error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped. The same command continues from there.", file=sys.stderr)
        return 130
    return 1


def _run(args: argparse.Namespace) -> int:
    corpus = read_corpus(args.corpus, args.review)
    chosen = approved(corpus.sections, corpus.agent, corpus.author)
    usable, left_out = usable_sections(chosen, corpus.agent, not args.include_contradictions)
    print(f"{len(chosen)} of {len(corpus.sections)} sections approved.")
    print(f"{_plural(len(left_out), 'approved section')} left out for a contradiction.")
    strata = plan(corpus.sections, usable, args.n, SEED)
    counts = [s.usable for s in strata]
    print(
        f"{len(strata)} strata of chapters and Reference, "
        f"with {min(counts)} to {max(counts)} usable sections each "
        f"(median {statistics.median(counts):g}). In book order: {' '.join(map(str, counts))}"
    )
    for stratum in strata:
        if not stratum.usable:
            print(f"No usable section, so no question: {stratum.id} ({stratum.place})")

    settings = load_settings(args.config).llm
    meter = UsageMeter(USAGE_FILE)
    effort = args.reasoning_effort if args.paid and settings.base_url is None else None
    if args.fake:
        llm, embedder, model = _StandIn(section_texts(chosen)), HashEmbedder(), "stand-in"
    else:
        need = estimate(
            corpus.sections, args.n, SEED, usable=usable, embedder=HashEmbedder(), limit=args.limit
        )
        print(
            f"From the start, about {need.tokens:,} input tokens for {need.calls} calls to "
            f"{settings.model}, at 4 characters a token.\n"
            "That is an upper guess: in the first run the real tokens were about 60% of it.\n"
            "Output comes on top, and what the model writes while it reasons counts as output.\n"
            f"Each rejected draft adds about {need.tokens // max(need.calls, 1):,}. The usage cap "
            "is what limits a run.\n"
            "(Neighbours by vector are chosen here by a stand-in, so a real run differs a little.)"
        )
        if not args.paid:
            print("Nothing was sent. Add --paid to make the questions, or --fake to try the run.")
            return 0
        # Before the neighbour model, which is slow to load: a missing key should show at once.
        llm = OpenAILLM(settings, meter, reasoning_effort=effort)
        embedder, model = _Cached(STEmbedder(NEIGHBOUR_MODEL)), settings.model

    try:
        result = generate(
            corpus.sections,
            llm,
            args.n,
            SEED,
            usable=usable,
            approved=chosen,
            embedder=embedder,
            out=args.out,
            model=model,
            base_url=settings.base_url,
            reasoning_effort=effort,
            max_rejected=args.max_rejected,
            early_stop=not args.no_early_stop,
            limit=args.limit,
        )
    finally:  # also when it stops early
        used = meter.recorded_here
        if any(used):  # a server on this computer is not metered
            print(f"This run used {used[0]:,} input and {used[1]:,} output tokens.")
    halves = [q.half for q in result.questions]
    print(
        f"{len(halves)} of {args.n} questions in {args.out}: {halves.count('tune')} to tune on, "
        f"{halves.count('held_out')} held out."
    )
    print(f"{_plural(result.rejected.total(), 'draft')} rejected.")
    for reason, count in result.rejected.most_common():
        print(f"  {reason}: {count}")
    if args.limit is not None and args.limit < args.n:
        print(
            f"Only the first {args.limit} were asked for. The rest: this command without --limit."
        )
    if not result.unfilled:
        return 0
    for missing in result.unfilled:
        print(f"No question for {missing}", file=sys.stderr)
    print(f"The set is short: {len(halves)} of {args.n} questions.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
