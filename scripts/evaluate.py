"""Score every setup of a grid on the tuning half, or one setup on the held-out half.

uv run python scripts/evaluate.py config/experiments/grid.yaml -p data/papers/ -q data/questions/
    -l data/labels/ -o results/run-001/ [--fake | --paid] [--fresh-replies]
    [[--single-facts RUN --corpus FOLDER] [--trials config/experiments/trials.yaml]
    | --held-out SETUP [--force REASON]]

The models run on this computer and no hosted service is called. A setup that needs one is refused
unless --paid is given. Each setup is saved when it is done, and the same command continues a run
that stopped.

The replies of a GPT reranker are kept in cache/rerank/, so that the passages that were labelled are
the ones that are scored, and nothing is paid for twice. --fresh-replies neither reads nor writes
them, to see whether a second run agrees with the first, and needs a new folder.

--trials then tries changes to the best setup, one at a time, and writes each decision to
ITERATION_LOG.md. The setup that they end with is written to config/final.yaml, a grid of one that
the other scripts take. A file there from another run is kept unless --replace-final is given. A
run without models writes both beside its results instead.

The held-out half is scored once, for one named setup of the grid: a repeat needs --force with a
reason, and both are recorded in data/held-out-runs.json. Single facts are no part of it, because
every tuning run showed the same ones.
"""

import argparse
import logging
import random
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import yaml

from mp4.config import Settings
from mp4.embedding import EmbeddingCache
from mp4.experiment import (
    ExperimentResult,
    OutsidePool,
    experiment_id,
    grid_base,
    load_grid,
    load_result,
    rank,
    run_grid,
)
from mp4.files import retried
from mp4.heldout import heldout
from mp4.improve import (
    Decision,
    Trial,
    figures,
    improve,
    kept_setup,
    load_trials,
    paid_trials,
    trials_with_stand_ins,
    with_change,
    write_final,
    write_log,
)
from mp4.inputs import Inputs
from mp4.llm import CapReached, LLMError, MeterError, UsageMeter
from mp4.load import PdfError
from mp4.questions import SingleFact, load_single_facts, usable_sections
from mp4.registry import has_hosted_reranker, with_stand_ins
from mp4.render import approved, read_corpus
from mp4.rerank import RerankError

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "embeddings"
REPLIES = ROOT / "cache" / "rerank"  # of a GPT reranker
USAGE_FILE = ROOT / "results" / "usage.json"  # the running total that the cap is checked against
GUARD = ROOT / "data" / "held-out-runs.json"
LOG = ROOT / "ITERATION_LOG.md"
FINAL = ROOT / "config" / "final.yaml"
SINGLE_FACTS = 20
SEED = 41

# A paid reranker gave out, but each setup that was done is saved.
_STOPPED = (CapReached, MeterError, RerankError)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("grid", type=Path, help="YAML file of the setups")
    parser.add_argument("-p", "--papers", type=Path, required=True, help="folder of chapter PDFs")
    parser.add_argument("-q", "--questions", type=Path, required=True, help="folder of questions")
    parser.add_argument("-l", "--labels", type=Path, default=ROOT / "data" / "labels")
    parser.add_argument("-o", "--out", type=Path, required=True, help="folder for the results")
    parser.add_argument(
        "--single-facts", type=Path, metavar="RUN", help="an earlier run with single-fact questions"
    )
    parser.add_argument("--corpus", type=Path, help="the curated corpus that they are checked in")
    parser.add_argument("--held-out", metavar="SETUP", help="score this one on the held-out half")
    parser.add_argument("--trials", type=Path, help="YAML file of changes to try on the best setup")
    parser.add_argument(
        "--replace-final", action="store_true", help="write over another run's final setup"
    )
    parser.add_argument("--force", metavar="REASON", help="score the held-out half once more")
    parser.add_argument(
        "--fresh-replies", action="store_true", help="ask a GPT reranker anew, and save nothing"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="stand-in models, on stand-in labels")
    mode.add_argument("--paid", action="store_true", help="allow setups that call a paid service")
    args = parser.parse_args(argv)
    if (args.single_facts is None) != (args.corpus is None):
        parser.error("--single-facts and --corpus are used together")
    if args.force is not None and not args.held_out:
        parser.error("--force is for --held-out")
    if args.replace_final and not args.trials:
        parser.error("--replace-final is for --trials")
    if args.trials and args.held_out:
        parser.error("--trials is for the tuning half")
    if args.fresh_replies and args.held_out:
        # Its labels are checked before it is scored, and the replies could differ in between.
        parser.error("--fresh-replies is for the tuning half")
    if args.fresh_replies and args.trials:
        parser.error("--fresh-replies is for a repeat of a setup, and not for trials")
    if args.single_facts and args.held_out:
        parser.error("--single-facts is for the tuning half: every tuning run showed the same ones")
    if args.fake and args.held_out:
        parser.error("the held-out half is not for a run without models")
    if args.fake and args.out.resolve().is_relative_to(FINAL.parent.resolve()):
        parser.error("a run without models writes nothing among the settings")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("mp4.experiment", "mp4.heldout"):
        logging.getLogger(name).setLevel(logging.INFO)
    # Instructor logs each failed call; the failure is already reported here.
    logging.getLogger("instructor").setLevel(logging.CRITICAL)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a redirected Windows stream is not UTF-8
            stream.reconfigure(errors="replace")
    before = None
    if args.held_out:
        try:
            before = _recorded()
        except OSError as error:
            print(
                f"Error: {GUARD} cannot be read: {error}\nNo question was asked, so the held-out "
                "half is as it was. Close what has the file open and try again.",
                file=sys.stderr,
            )
            return 1
    code = 1
    go_on = "" if args.held_out else " The same command continues from there."
    try:
        return _run(args)
    except _STOPPED as error:
        print(f"Stopped: {error}.{go_on}", file=sys.stderr)
    except ModuleNotFoundError as error:
        print(f"Error: {error}. Run `uv sync --extra pdf`.", file=sys.stderr)
    # The labels' and results' own errors are ValueErrors, and a missing key is an LLMError.
    except (LLMError, OSError, ValueError, RuntimeError, PdfError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print(f"Stopped.{go_on}", file=sys.stderr)
        code = 130
    if args.held_out:
        _say_whether_it_counts(before)
    return code


def _recorded() -> bytes | None:
    try:
        return retried(GUARD.read_bytes)
    except FileNotFoundError:
        return None


def _say_whether_it_counts(before: bytes | None) -> None:
    try:
        now = _recorded()
    except OSError as error:
        print(
            f"Whether this run was recorded is not known, because {GUARD} cannot be read: {error}\n"
            "Look in it before anything else is run on the held-out half.",
            file=sys.stderr,
        )
        return
    if now == before:
        print("This run was not recorded, so the held-out half is as it was.", file=sys.stderr)
    else:
        print(
            f"The held-out half is now recorded as used, in {GUARD}. Running it again needs "
            "--force with a reason.",
            file=sys.stderr,
        )


def _run(args: argparse.Namespace) -> int:
    grid = load_grid(args.grid)
    trials = _trials(args)  # a mistake in the file should show before the grid is run
    if args.fake:
        grid = with_stand_ins(grid)
    inputs = Inputs(
        args.papers,
        args.questions,
        args.labels,
        single_facts=_single_facts(args.single_facts, args.corpus) if args.single_facts else (),
        embed=None if args.fake else EmbeddingCache(CACHE).embed,
        stand_in=args.fake,
        paid=args.paid,
        meter=UsageMeter(USAGE_FILE),
        replies=None if args.fresh_replies else REPLIES,
    )
    if args.held_out:
        named = {experiment_id(s): s for s in grid}
        if args.held_out not in named:
            raise ValueError(f"no setup is named {args.held_out!r}: use one of {', '.join(named)}")
        result = heldout(
            named[args.held_out],
            force=args.force is not None,
            reason=args.force,
            inputs=inputs,
            guard=GUARD,
            out=args.out,
        )
        print("The held-out half:")
        _show([result])
        print(f"The run is recorded in {GUARD}. Commit that file with the result.")
        return 0

    _prepare(args, grid, trials, inputs)
    started = time.perf_counter()
    results = rank(run_grid(grid, inputs=inputs, out=args.out))
    print(f"{len(results)} setups on the tuning half in {time.perf_counter() - started:.1f} s:")
    _show(results)
    print(f"Best by NDCG@5, then MRR: {results[0].experiment_id}")
    if len({tuple((k, v) for k, v in r.machine.items() if k != "device") for r in results}) > 1:
        print("The setups were timed on different machines, so their times do not compare.")
    if args.trials:
        _try(args, trials, results[0], inputs)
    if args.fake:
        print("These come from stand-in models and labels: the scores mean nothing.")
    return 0


def _trials(args: argparse.Namespace) -> list[Trial]:
    trials = load_trials(args.trials) if args.trials else []
    return trials_with_stand_ins(trials) if args.fake else trials


def _prepare(
    args: argparse.Namespace, grid: list[Settings], trials: list[Trial], inputs: Inputs
) -> None:
    """Refuse at once what a paid search would be refused for later, and say what it may cost."""
    inputs.refuse_unrunnable(grid)
    paid, tried = [s for s in grid if has_hosted_reranker(s)], paid_trials(grid, trials)
    if not paid and not tried:
        return
    if not args.paid:
        change = ", ".join(f"{k} {v}" for k, v in tried[0].change.items())
        raise ValueError(f"a trial calls a paid service ({change}): add --paid to allow it")
    if args.fresh_replies:
        for path in (args.out / f"{experiment_id(s)}.json" for s in paid):
            if path.exists() and load_result(path).saved_replies != 0:
                raise ValueError(f"{path} was not made with fresh replies: name a new folder")
    inputs.connect([*paid, *(with_change(grid[0], t) for t in tried)])
    print(inputs.paid_note(len(paid) + len(tried), len(inputs.questions("tune"))), flush=True)


def _try(
    args: argparse.Namespace, trials: list[Trial], base: ExperimentResult, inputs: Inputs
) -> None:
    try:
        decisions = improve(
            base, trials, lambda setup: run_grid([setup], inputs=inputs, out=args.out)[0]
        )
    except OutsidePool as error:
        raise OutsidePool(
            f"{error}\nTo label what the trials find: scripts/make_labels.py with --extend "
            f"{args.grid} --setup {base.experiment_id} --trials {args.trials} --reason TEXT"
        ) from error
    print(f"\n{len(decisions)} changes tried, each on the setup kept so far:")
    for d in decisions:
        print(
            f"  {'kept' if d.kept else 'dropped'}: {d.change}, on {d.setup_before}\n"
            f"    before {figures(d.before)}\n    after  {figures(d.after)}\n"
            f"    delta  {figures(d.delta, '+.4f')}"
        )
    print(f"End of the trials: {kept_setup(base, decisions)}")
    log = args.out / LOG.name if args.fake else LOG
    today = datetime.now().astimezone().date().isoformat()
    added = write_log(log, args.out.resolve().name, decisions, today)
    print(f"{added} new entries in {log}")
    ended = load_result(args.out / f"{kept_setup(base, decisions)}.json")
    _write_final(args, ended.config, decisions)


def _write_final(args: argparse.Namespace, settings, decisions: Sequence[Decision]) -> None:
    path = args.out / "final.yaml" if args.fake else FINAL
    write_final(
        path,
        settings,
        base=grid_base(args.grid),
        run=args.out.resolve().name,
        decisions=decisions,
        replace=args.replace_final,
    )
    print(f"That setup is written to {path}")


def _single_facts(run: Path, folder: Path) -> list[SingleFact]:
    corpus = read_corpus(folder)
    usable, _ = usable_sections(
        approved(corpus.sections, corpus.agent, corpus.author), corpus.agent
    )
    kept = load_single_facts(run, usable).kept
    if len(kept) < SINGLE_FACTS:
        raise ValueError(f"only {len(kept)} single-fact questions fit, not {SINGLE_FACTS}")
    return random.Random(SEED).sample(kept, SINGLE_FACTS)


def _show(results: Sequence[ExperimentResult]) -> None:
    width = max(len(r.experiment_id) for r in results)
    print(
        f"\nBroad questions ({len(results[0].query_results)}). Times are for one search, on "
        f"{results[0].machine['processor']}.\nOutside pool: passages in the first 5 places, over "
        "all questions, that were never labelled and count as not relevant.\n"
        f"{'setup':{width}}  NDCG@5    MRR  Recall@5  Precision@5  outside pool  median ms  p95 ms  device"
    )
    for r in results:
        m, ms = r.metrics, r.latency_ms
        print(
            f"{r.experiment_id:{width}}  {m['ndcg@5']:6.3f}  {m['mrr']:5.3f}  {m['recall@5']:8.3f}"
            f"  {m['precision@5']:11.3f}  {r.outside_pool:12}  {ms['median']:9.1f}  {ms['p95']:6.1f}  "
            f"{r.machine['device']}"
        )
    if results[0].single_facts:
        print(
            f"\nSingle-fact questions ({len(results[0].single_facts.query_results)}), which are in "
            f"none of the figures above\n{'setup':{width}}  Recall@5    MRR  in no passage whole"
        )
        for r in results:
            f = r.single_facts
            print(
                f"{r.experiment_id:{width}}  {f.metrics['recall@5']:8.3f}  {f.metrics['mrr']:5.3f}"
                f"  {f.without_passage:19}"
            )
    print()


if __name__ == "__main__":
    sys.exit(main())
