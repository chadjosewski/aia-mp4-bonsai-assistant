"""Label which chunks are relevant to each question, for all three chunkers.

uv run python scripts/make_labels.py <chapter PDFs> -q data/questions/ -o data/labels/
    [--fake | --paid] [--half held_out] [--sheet FILE | --score FILE]

Without --fake or --paid nothing is made: it prints what a paid run would send. The tuning half is
labelled unless the held-out one is asked for, and results of the held-out half are never shown.
The exit code is 1 if a perfect search over the tuning labels would still miss the ceiling.
--sheet also writes pairs for the author to judge blind, and --score reads the filled sheet.
"""

import argparse
import logging
import re
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from mp4.base import BaseEmbedder, BaseLLM
from mp4.chunking import FixedChunker, RecursiveChunker, SemanticChunker
from mp4.config import Settings, load_settings
from mp4.embedding import EmbeddingCache, HashEmbedder, STEmbedder
from mp4.llm import CapReached, LLMError, MeterError, MissingKey, OpenAILLM, UsageMeter
from mp4.load import PdfError, load_pdf
from mp4.pipeline import Pipeline
from mp4.questions import FILES, load_questions
from mp4.registry import build_chunker
from mp4.relevance import (
    Labels,
    Unlabelled,
    build_pools,
    ceiling,
    estimate,
    label,
    load_judged,
)
from mp4.schemas import Chunk
from mp4.spotcheck import conflicts, score_sheet, write_sheet

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "baseline.yaml"
USAGE_FILE = ROOT / "results" / "usage.json"  # the running total that the cap is checked against
CACHE = ROOT / "cache" / "embeddings"
CHUNKERS = ("fixed", "recursive", "semantic")
EMBEDDERS = ("all-MiniLM-L6-v2", "all-mpnet-base-v2")
MIN_PRECISION, MIN_RECALL = 0.75, 0.90  # of a perfect search, for the setups to be comparable
MIN_AGREEMENT = 0.80

# The model gave out, but what was labelled is saved and the run can go on.
_STOPPED = (CapReached, LLMError, MeterError)


class _StandIn(BaseLLM):
    """Calls every third passage relevant, to try a run without a model."""

    def generate(self, prompt, system_prompt, temperature=None):
        raise NotImplementedError

    def structured(self, prompt, system_prompt, response_model):
        count = int(re.search(r"passage, 1 to (\d+)\.", prompt)[1])
        return response_model.model_validate(
            {"verdicts": [{"passage": n, "relevant": n % 3 == 0} for n in range(1, count + 1)]}
        )


def _rough_tokens(text: str) -> int:
    """Near what the MiniLM tokenizer counts, without loading it: long words are several pieces."""
    return len(re.findall(r"\w{1,8}|[^\w\s]", text))


def _stand_in_chunker(settings: Settings):
    kind, size, overlap = settings.chunker.kind, settings.chunker.size, settings.chunker.overlap
    if kind == "semantic":
        return SemanticChunker(HashEmbedder(), size, counter=_rough_tokens)
    cls = {"fixed": FixedChunker, "recursive": RecursiveChunker}[kind]
    return cls(size, overlap, counter=_rough_tokens)


def _with(settings: Settings, **sections: dict) -> Settings:
    data = settings.model_dump()
    for section, values in sections.items():
        data[section] |= values
    return Settings.model_validate(data)


def setups(
    chunks: list[Chunk],
    embedders: list[BaseEmbedder],
    settings: Settings,
    embed: Callable[[BaseEmbedder, list[str]], np.ndarray] | None,
) -> list[Pipeline]:
    """The first-stage searches to be compared over these chunks: dense and hybrid with each
    embedder, and BM25. `embed` stands in for the embedders' own on the chunks, to use a cache."""
    embed = embed or (lambda embedder, texts: embedder.embed(texts))
    made = []
    for embedder in embedders:
        vectors = embed(embedder, [c.content for c in chunks])
        for kind in ("dense", "hybrid"):
            chosen = _with(settings, embedder={"model": embedder.name}, retriever={"kind": kind})
            made.append(Pipeline(chosen, chunks, vectors, embedder))
    made.append(Pipeline(_with(settings, retriever={"kind": "bm25"}), chunks, None))
    return made


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("papers", type=Path, help="folder of chapter PDFs")
    parser.add_argument("-q", "--questions", type=Path, required=True)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--half", choices=list(FILES), default="tune")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings YAML")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="stand-in labels, without a model")
    mode.add_argument("--paid", action="store_true", help="call the model in the settings")
    mode.add_argument("--score", type=Path, help="score this filled sheet against the labels")
    parser.add_argument("--sheet", type=Path, help="also write 30 blind pairs to this .xlsx file")
    args = parser.parse_args(argv)
    if args.sheet and not (args.fake or args.paid):
        parser.error("--sheet needs labels: use it with --paid or --fake")
    if (args.sheet or args.score) and args.half != "tune":
        parser.error("a sheet is only made from the tuning half")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("mp4.relevance").setLevel(logging.INFO)
    # Instructor logs each failed call; the failure is already reported here.
    logging.getLogger("instructor").setLevel(logging.CRITICAL)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a redirected Windows stream is not UTF-8
            stream.reconfigure(errors="replace")
    try:
        return _score(args) if args.score else _run(args)
    except MissingKey as error:
        print(f"Error: {error}", file=sys.stderr)
    except _STOPPED as error:
        print(
            f"Stopped: {error}\nWhat was labelled is saved in {args.out}. "
            "The same command continues from there.",
            file=sys.stderr,
        )
    except ModuleNotFoundError as error:
        print(f"Error: {error}. Run `uv sync --extra pdf`.", file=sys.stderr)
    except (OSError, ValueError, PdfError) as error:  # LabelMismatch is a ValueError
        print(f"Error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped. The same command continues from there.", file=sys.stderr)
        return 130
    return 1


def _run(args: argparse.Namespace) -> int:
    if args.sheet and args.sheet.exists():
        raise FileExistsError(f"{args.sheet} exists already and may hold answers")
    settings = load_settings(args.config)
    questions = load_questions(args.questions, args.half)
    paths = sorted(p for p in args.papers.iterdir() if p.suffix.lower() == ".pdf")
    if not paths:
        raise ValueError(f"no PDF in {args.papers}")
    # By id, so that a file that is there twice is chunked once, as when it is ingested.
    documents = {d.id: d for d in map(load_pdf, paths)}.values()

    if args.paid:
        # Before the models, which are slow to load: a missing key should show at once.
        llm, model = OpenAILLM(settings.llm, UsageMeter(USAGE_FILE)), settings.llm.model
        embedders, embed = [STEmbedder(name) for name in EMBEDDERS], EmbeddingCache(CACHE).embed
    else:
        llm, model = _StandIn(), "stand-in"
        embedders, embed = [HashEmbedder(256), HashEmbedder(512)], None

    print(f"{len(questions)} questions of the {args.half} half, {len(documents)} PDFs.")
    chunks, pools, total = {}, {}, 0
    for kind in CHUNKERS:
        chosen = _with(settings, chunker={"kind": kind})
        chunker = build_chunker(chosen, embedders[0]) if args.paid else _stand_in_chunker(chosen)
        chunks[kind] = [c for d in documents for c in chunker.chunk(d)]
        searches = setups(chunks[kind], embedders, chosen, embed)
        pools[kind] = build_pools(questions, searches, chunks[kind])
        sizes = [len(p.chunks) for p in pools[kind].values()]
        need = estimate(questions, pools[kind])
        total += need.tokens
        print(
            f"{kind}: {len(chunks[kind]):,} chunks; pools of {statistics.mean(sizes):.1f} on "
            f"average and {max(sizes)} at most; {sum(p.split for p in pools[kind].values())} "
            f"quotes split across chunks; {need.calls} calls, about {need.tokens:,} input tokens"
        )
    print(
        f"All three: about {total:,} input tokens to {settings.llm.model} from the start, at 4 "
        "characters a token.\nA reply that is not complete is asked for again and adds to that. "
        "The usage cap is what limits a run."
    )
    if not args.paid:
        print("(Chunks and pools are made here by stand-ins, so a real run differs.)")
    if not (args.fake or args.paid):
        print("Nothing was sent. Add --paid to make the labels, or --fake to try the run.")
        return 0

    tuning = args.half == "tune"  # nothing about the other half's labels is shown or signalled
    failed, missed = [], []
    try:
        for kind in CHUNKERS:
            out = args.out / kind
            try:
                labels = label(
                    questions,
                    pools[kind],
                    llm,
                    out=out,
                    model=model,
                    base_url=settings.llm.base_url,
                    half=args.half,
                )
            except Unlabelled as error:  # these questions' fault, so the next chunker may do well
                failed.append(f"{kind}: {error}")
                continue
            print(f"{kind}: {len(labels)} questions labelled in {out / FILES[args.half]}")
            if tuning and not _meets_ceiling(labels):
                missed.append(kind)
    finally:  # also when something else then stops the run
        for failure in failed:
            print(failure, file=sys.stderr)
    if failed:
        print(
            f"The labels are incomplete{', so no sheet was written' if args.sheet else ''}. "
            "The same command asks for the missing ones again.",
            file=sys.stderr,
        )
    elif tuning:
        judged = {kind: load_judged(args.out / kind) for kind in CHUNKERS}
        print(
            f"{conflicts(judged)} pairs of question and passage text were judged relevant in one "
            "place and not relevant in another."
        )
        if args.sheet:
            made = [c for found in chunks.values() for c in found]
            left_out = write_sheet(args.sheet, questions, judged, made)
            print(
                f"Pairs to judge are in {args.sheet}. The {left_out} with both verdicts were left "
                f"off it. Score it with --score {args.sheet}"
            )
    if missed:
        print(
            f"The ceiling is missed for {', '.join(missed)}: do not compare setups on these labels.",
            file=sys.stderr,
        )
    return 1 if failed or missed else 0


def _meets_ceiling(labels: Labels) -> bool:
    precision, recall = ceiling(labels)
    passed = precision >= MIN_PRECISION and recall >= MIN_RECALL
    print(
        f"  Best possible Precision@5 {precision:.3f} (at least {MIN_PRECISION:.2f}) and Recall@5 "
        f"{recall:.3f} (at least {MIN_RECALL:.2f}): {'pass' if passed else 'MISS'}\n"
        "  Passages outside the pool count as not relevant.\n"
        f"  {sum(not relevant for relevant in labels.values())} questions have no relevant chunk"
    )
    return passed


def _score(args: argparse.Namespace) -> int:
    judged = {kind: load_judged(args.out / kind) for kind in CHUNKERS}
    score = score_sheet(args.score, judged)
    passed = score.agreement >= MIN_AGREEMENT
    print(
        f"The author and the model agree on {score.agreed} of {score.pairs} pairs: "
        f"{score.agreement:.2f} (at least {MIN_AGREEMENT:.2f}): {'pass' if passed else 'MISS'}\n"
        "Pairs labelled by a quote are not in it: only what the model judged is checked."
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
