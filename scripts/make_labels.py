"""Label which chunks are relevant to each question, for all three chunkers.

uv run python scripts/make_labels.py <chapter PDFs> -q data/questions/ -o data/labels/
    [--fake | --paid | --to-review FILE | --reviewed FILE] [--half held_out] [--chunker KIND] [--sheet FILE | --score FILE]
    [--settled-by LABELS] [--extend GRID --reason TEXT [--setup NAME [--trials FILE]] [--paid-search]]

Without --fake or --paid nothing is made: it prints what a paid run would send. The tuning half is
labelled unless the held-out one is asked for, and results of the held-out half are never shown.
The exit code is 1 if a perfect search over the tuning labels would still miss the ceiling.
--sheet also writes pairs for the author to judge blind, and --score reads the filled sheet.

--to-review writes the passages that a model would be asked about to a file, for reviewers to judge by
prompts/relevance_review_v1.md, and --reviewed makes the labels from their verdicts. Neither calls a
hosted model. The file holds the questions, so that of the held-out half is not for opening.

--settled-by takes labels made when every key point counted. What they found to state none of them
states no core point either, and is not asked about again.

--extend adds to labels that exist: it asks only about passages that the setups of a grid put in
their first places and that have no verdict. --setup takes one setup of the grid, and --trials every
setup that those changes to it can lead to. The label folder is first copied to a dated one beside
it. Every setup is then to be scored again, in a new folder. A setup with a paid reranker is refused
without --paid or --paid-search. The second allows the searches alone, also where nothing is judged.
"""

import argparse
import logging
import re
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

from mp4.base import BaseEmbedder, BaseLLM
from mp4.config import Settings, load_settings
from mp4.embedding import EmbeddingCache, HashEmbedder, STEmbedder
from mp4.experiment import experiment_id, load_grid
from mp4.extend import back_up, extend, refuse_changed, unjudged
from mp4.files import save_json
from mp4.improve import load_trials, reachable, trials_with_stand_ins
from mp4.inputs import Inputs
from mp4.llm import CapReached, LLMError, MeterError, MissingKey, OpenAILLM, UsageMeter
from mp4.load import PdfError, load_pdf
from mp4.pipeline import Pipeline
from mp4.questions import FILES, load_questions
from mp4.registry import (
    build_chunker,
    build_stand_in_chunker,
    has_hosted_reranker,
    with_stand_ins,
)
from mp4.relevance import (
    MIN_PRECISION,
    MIN_RECALL,
    STAND_IN,
    Labels,
    Reviewed,
    Reviews,
    Unlabelled,
    build_pools,
    ceiling,
    estimate,
    label,
    load_judged,
    meets_ceiling,
    settle,
    to_review,
)
from mp4.rerank import RerankError
from mp4.schemas import Chunk
from mp4.spotcheck import conflicts, score_sheet, write_sheet

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "baseline.yaml"
USAGE_FILE = ROOT / "results" / "usage.json"  # the running total that the cap is checked against
CACHE = ROOT / "cache" / "embeddings"
REPLIES = ROOT / "cache" / "rerank"  # of a GPT reranker
CHUNKERS = ("fixed", "recursive", "semantic")
EMBEDDERS = ("all-MiniLM-L6-v2", "all-mpnet-base-v2")
MIN_AGREEMENT = 0.80

# The model gave out, but what was labelled is saved and the run can go on.
_STOPPED = (CapReached, LLMError, MeterError, RerankError)


class _StandIn(BaseLLM):
    """Calls every third passage relevant, to try a run without a model."""

    def generate(self, prompt, system_prompt, temperature=None):
        raise NotImplementedError

    def structured(self, prompt, system_prompt, response_model, temperature=None):
        count = int(re.search(r"passage, 1 to (\d+)\.", prompt)[1])
        return response_model.model_validate(
            {"verdicts": [{"passage": n, "relevant": n % 3 == 0} for n in range(1, count + 1)]}
        )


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
            chosen = settings.changed(embedder={"model": embedder.name}, retriever={"kind": kind})
            made.append(Pipeline(chosen, chunks, vectors, embedder))
    made.append(Pipeline(settings.changed(retriever={"kind": "bm25"}), chunks, None))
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
    mode.add_argument("--to-review", type=Path, metavar="FILE", help="write what is to be judged")
    mode.add_argument("--reviewed", type=Path, metavar="FILE", help="take the verdicts from here")
    mode.add_argument("--score", type=Path, help="score this filled sheet against the labels")
    parser.add_argument("--chunker", choices=CHUNKERS, help="only for this one")
    parser.add_argument("--sheet", type=Path, help="also write 30 blind pairs to this .xlsx file")
    parser.add_argument(
        "--settled-by", type=Path, metavar="LABELS", help="labels made on every key point"
    )
    parser.add_argument("--extend", type=Path, metavar="GRID", help="add what these setups find")
    parser.add_argument("--setup", metavar="NAME", help="only this one of them")
    parser.add_argument("--trials", type=Path, metavar="FILE", help="and what these changes find")
    parser.add_argument("--reason", help="why the labels are extended, to be kept with them")
    parser.add_argument(
        "--paid-search", action="store_true", help="allow searches that call a paid service"
    )
    args = parser.parse_args(argv)
    if args.extend:
        if not (args.reason or "").strip():
            parser.error("--extend needs a --reason")
        if args.sheet or args.score:
            parser.error("a sheet is not made or scored while labels are extended")
        if args.settled_by:
            parser.error("--settled-by is for labels that are made anew")
    elif args.setup or args.trials or args.reason or args.paid_search:
        parser.error("--setup, --trials, --reason and --paid-search are for --extend")
    if args.trials and not args.setup:
        parser.error("--trials needs the --setup that is changed")
    if args.sheet and not (args.fake or args.paid or args.reviewed):
        parser.error("--sheet needs labels: use it with --paid, --reviewed or --fake")
    if args.chunker and (args.sheet or args.score or args.extend):
        parser.error("--chunker is for labels alone: a sheet needs all, and --extend goes by setup")
    if args.to_review and args.to_review.exists():
        parser.error(f"{args.to_review} exists already")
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
        if args.extend:
            return _extend(args)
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
    # LabelMismatch is a ValueError, and a reranker's errors are RuntimeErrors.
    except (OSError, ValueError, RuntimeError, PdfError, yaml.YAMLError) as error:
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

    real = bool(args.paid or args.to_review or args.reviewed)
    if real:
        # Before the models, which are slow to load: a missing key should show at once.
        llm, model = _judge_by(args, settings)
        embedders, embed = [STEmbedder(name) for name in EMBEDDERS], EmbeddingCache(CACHE).embed
    else:
        llm, model = _StandIn(), STAND_IN
        embedders, embed = [HashEmbedder(256), HashEmbedder(512)], None

    print(f"{len(questions)} questions of the {args.half} half, {len(documents)} PDFs.")
    kinds = (args.chunker,) if args.chunker else CHUNKERS
    chunks, pools, total = {}, {}, 0
    for kind in kinds:
        chosen = settings.changed(chunker={"kind": kind})
        chunker = build_chunker(chosen, embedders[0]) if real else build_stand_in_chunker(chosen)
        chunks[kind] = [c for d in documents for c in chunker.chunk(d)]
        searches = setups(chunks[kind], embedders, chosen, embed)
        pools[kind] = build_pools(questions, searches, chunks[kind])
        if args.settled_by and (real or args.fake):  # else the chunks are only like them
            before = load_judged(args.settled_by / kind, args.half)
            screen = STAND_IN if args.fake else settings.llm.model
            made_with = {"model": screen, "base_url": settings.llm.base_url}
            pools[kind] = settle(questions, pools[kind], before, **made_with)
        sizes = [len(p.chunks) for p in pools[kind].values()]
        need = estimate(questions, pools[kind])
        total += need.tokens
        print(
            f"{kind}: {len(chunks[kind]):,} chunks; pools of {statistics.mean(sizes):.1f} on "
            f"average and {max(sizes)} at most; {sum(p.split for p in pools[kind].values())} "
            f"quotes split across chunks; {need.calls} calls, about {need.tokens:,} input tokens"
        )
    print(
        f"In all: about {total:,} input tokens to {settings.llm.model} from the start, at 4 "
        "characters a token.\nA reply that is not complete is asked for again and adds to that. "
        "The usage cap is what limits a run."
    )
    if args.to_review:
        return _write_to_review(args, questions, pools.values())
    if not real:
        print("(Chunks and pools are made here by stand-ins, so a real run differs.)")
    if args.settled_by and not (real or args.fake):
        print("Verdicts that hold from the earlier labels are not taken off this estimate.")
    if not (args.fake or real):
        print("Nothing was sent. Add --paid to make the labels, or --fake to try the run.")
        return 0

    tuning = args.half == "tune"  # nothing about the other half's labels is shown or signalled
    failed, missed = [], []
    try:
        for kind in kinds:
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
        judged = {kind: load_judged(args.out / kind) for kind in kinds}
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


def _judge_by(args: argparse.Namespace, settings: Settings) -> tuple[BaseLLM, str]:
    """What gives the verdicts of a real run, and its name."""
    if args.paid:
        return OpenAILLM(settings.llm, UsageMeter(USAGE_FILE)), settings.llm.model
    if args.reviewed:
        llm = Reviewed(Reviews.model_validate_json(args.reviewed.read_bytes()))
        return llm, llm.name
    return _StandIn(), settings.llm.model  # it is not asked


def _write_to_review(
    args: argparse.Namespace, questions, pools, sent: str = "Nothing was sent."
) -> int:
    entries = to_review(questions, pools)
    save_json(args.to_review, [e.model_dump() for e in entries])
    print(f"{len(entries)} different passages to review are in {args.to_review}. {sent}")
    return 0


def _to_label(args: argparse.Namespace) -> list[Settings]:
    """The setups whose first places have to be labelled."""
    grid = load_grid(args.extend)
    if args.fake:
        grid = with_stand_ins(grid)
    if not args.setup:
        return grid
    named = {experiment_id(s): s for s in grid}
    if args.setup not in named:
        raise ValueError(f"no setup is named {args.setup!r}: use one of {', '.join(named)}")
    if not args.trials:
        return [named[args.setup]]
    trials = load_trials(args.trials)
    return reachable(named[args.setup], trials_with_stand_ins(trials) if args.fake else trials)


def _extend(args: argparse.Namespace) -> int:
    settings, wanted = load_settings(args.config), _to_label(args)
    # Before the search's models, which are slow to load: a missing key should show at once.
    llm, model = _StandIn(), STAND_IN if args.fake else settings.llm.model
    if args.paid or args.to_review or args.reviewed:
        llm, model = _judge_by(args, settings)
    made_with = {
        "model": model,
        "base_url": settings.llm.base_url,
    }
    inputs = Inputs(
        args.papers,
        args.questions,
        args.out,
        embed=None if args.fake else EmbeddingCache(CACHE).embed,
        stand_in=args.fake,
        paid=args.paid or args.paid_search,
        paid_flag="--paid-search",
        meter=UsageMeter(USAGE_FILE),
        replies=REPLIES,
    )
    inputs.refuse_unrunnable(wanted)
    questions = inputs.questions(args.half)
    judged = inputs.labels(wanted, args.half, questions, to_extend=True)
    print(
        f"{len(wanted)} setups to label for, on {len(questions)} questions of the {args.half} half."
    )
    if paid := [s for s in wanted if has_hosted_reranker(s)]:
        inputs.connect(paid)
        print(inputs.paid_note(len(paid), len(questions)), flush=True)

    pools, new_pools, passages, tokens = {}, [], 0, 0
    for kind, labels in judged.items():
        setups = [s for s in wanted if s.chunker.kind == kind]
        chunks = inputs.chunks(setups[0])
        if not (args.fake or args.paid or args.reviewed):  # nothing is judged now
            made_with["model"] = labels[0].made_from["model"]
        refuse_changed(labels, questions, chunks, **made_with)
        searches = [inputs.pipeline(s, labels) for s in setups]
        pools[kind] = build_pools(questions, searches, chunks)
        new = unjudged(pools[kind], labels)
        new_pools.append(new)
        need = estimate([q for q in questions if q.id in new], new)
        count = sum(len(p.chunks) for p in new.values())
        passages, tokens = passages + count, tokens + need.tokens
        print(
            f"{kind}: {count} new passages for {len(new)} questions, beside "
            f"{sum(len(q.judgements) for q in labels)} with a verdict; {need.calls} calls, about "
            f"{need.tokens:,} input tokens"
        )
    print(
        f"In all: {passages} new passages, about {tokens:,} input tokens to {settings.llm.model}, "
        "at 4 characters a token.\nA reply that is not complete is asked for again and adds to "
        "that. The usage cap is what limits a run."
    )
    searched = any(map(has_hosted_reranker, wanted))
    sent = "No passage was sent to be judged." if searched else "Nothing was sent."
    if args.to_review:
        return _write_to_review(args, questions, new_pools, sent)
    if not (args.fake or args.paid or args.reviewed):
        print(f"{sent} Add --paid to label them, or --fake to try it on stand-in labels.")
        return 0

    names = {kind: [experiment_id(s) for s in wanted if s.chunker.kind == kind] for kind in judged}
    if passages:
        backup, made = back_up(args.out, names, args.reason, args.half)
        print(f"The labels as they were {'are now' if made else 'are still'} in {backup}")

    failed, missed = [], []
    for kind, found in pools.items():
        try:
            labels = extend(
                questions,
                found,
                llm,
                out=args.out / kind,
                chunks=inputs.chunks(next(s for s in wanted if s.chunker.kind == kind)),
                setups=names[kind],
                reason=args.reason,
                half=args.half,
                **made_with,
            )
        except Unlabelled as error:  # the next chunker may do well
            failed.append(kind)
            print(f"{kind}: {error}", file=sys.stderr)
            continue
        print(f"{kind}: extended in {args.out / kind / FILES[args.half]}")
        if args.half == "tune" and not _meets_ceiling(labels):
            missed.append(kind)
    if failed:
        print("The same command asks for the missing ones again.", file=sys.stderr)
    if missed:
        print(
            f"The ceiling is missed for {', '.join(missed)}: do not compare setups on these labels.",
            file=sys.stderr,
        )
    if passages:
        print("Results from before are out of date: score every setup again, in a new folder.")
    return 1 if failed or missed else 0


def _meets_ceiling(labels: Labels) -> bool:
    precision, recall = ceiling(labels)
    passed = meets_ceiling(labels)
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
