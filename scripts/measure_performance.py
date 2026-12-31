"""Measure the final setup's speed, memory and index size, and check that its two runs agree.

uv run python scripts/measure_performance.py config/experiments/grid.yaml SETUP -p data/papers/
    -q data/questions/ --runs results/run-001/SETUP.json results/run-002/SETUP.json
    -o results/run-001/performance.json [--fake | --paid]

It builds the index from the PDFs without any cache, then answers the tuning questions one by one,
timing the search and the rest apart. Without --fake or --paid nothing is sent: it prints what a
paid run would send. A measurement that stops is not saved and starts again from the beginning,
since times taken on two occasions do not make one measurement. --runs are two saved results of the
setup, from evaluate.py. The exit code is 1 if they differ by more than 5% in a metric, or if any
question takes longer than the target or gets no answer. The charts read the file from the folder of
the first run.
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

from mp4.answers import Asked, estimate, search_note
from mp4.base import BaseLLM
from mp4.config import Settings
from mp4.experiment import _machine, _models, experiment_id, load_grid, load_result
from mp4.files import save_json
from mp4.inputs import index_fingerprint, questions_fingerprint
from mp4.llm import CapReached, LLMError, MeterError, MissingKey, OpenAILLM, UsageMeter
from mp4.load import PdfError, document_id
from mp4.performance import Spread, Times, ask_all, gpu_peaks, index_bytes, process_peak
from mp4.pipeline import IngestError, Pipeline
from mp4.questions import load_questions
from mp4.registry import build_stand_in_chunker, has_hosted_reranker, with_stand_ins
from mp4.relevance import chunks_fingerprint, documents_fingerprint
from mp4.repeats import TOLERANCE, Repeat, compare_repeats
from mp4.rerank import RerankError

ROOT = Path(__file__).resolve().parents[1]
USAGE_FILE = ROOT / "results" / "usage.json"  # the running total that the cap is checked against
TARGET_S = 5.0  # for one question, search and answer together

_STOPPED = (CapReached, LLMError, MeterError, RerankError)


class _StandIn(BaseLLM):
    """Cites the first passage, at once."""

    def structured(self, prompt, system_prompt, response_model, temperature=None):
        return response_model.model_validate({"answer": "A stand-in answer [1].", "covered": True})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("grid", type=Path, help="YAML file of the setups")
    parser.add_argument("setup", help="the name of one of them, as evaluate.py prints it")
    parser.add_argument("-p", "--papers", type=Path, required=True, help="folder of chapter PDFs")
    parser.add_argument("-q", "--questions", type=Path, required=True, help="folder of questions")
    parser.add_argument(
        "--runs", type=Path, nargs=2, required=True, metavar=("FIRST", "SECOND"),
        help="two saved results of the setup",
    )  # fmt: skip
    parser.add_argument("-o", "--out", type=Path, required=True, help="JSON file to write")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="stand-in models")
    mode.add_argument("--paid", action="store_true", help="call the model in the settings")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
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
        print(f"Stopped: {error}\nNothing was saved.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, PdfError, IngestError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped. Nothing was saved.", file=sys.stderr)
        return 130
    return 1


def _run(args: argparse.Namespace) -> int:
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists already: name another file, or move it away")
    grid = load_grid(args.grid)
    if args.fake:
        grid = with_stand_ins(grid)
    named = {experiment_id(s): s for s in grid}
    if args.setup not in named:
        raise ValueError(f"no setup is named {args.setup!r}: use one of {', '.join(named)}")
    settings, meter = named[args.setup], UsageMeter(USAGE_FILE)
    if has_hosted_reranker(settings) and not args.paid:
        raise ValueError(f"{args.setup} calls a paid service: add --paid to allow it")
    llm = _StandIn() if args.fake else None
    if args.paid:  # before the slow work: a missing key should show at once
        llm = OpenAILLM(settings.llm, meter)
    repeat, made_from = _compared(args.runs, settings)
    questions = load_questions(args.questions, "tune")
    if questions_fingerprint(questions) != made_from["questions"]:
        raise ValueError("the runs were scored on other questions than these")

    paths = sorted(p for p in args.papers.iterdir() if p.suffix.lower() == ".pdf")
    chunker = build_stand_in_chunker(settings) if args.fake else None
    pipeline, report = Pipeline.ingest(paths, settings, chunker, meter)
    documents = documents_fingerprint(document_id(p.read_bytes()) for p in paths)
    index = index_fingerprint(settings, documents, chunks_fingerprint(pipeline.chunks))
    if index != made_from["index"]:
        raise ValueError(
            "the runs were made from other PDFs or passages than these, so their scores are not "
            "those of the index that is measured"
        )
    size = index_bytes(pipeline)
    print(
        f"{len(report.ingested)} PDFs became {report.chunks:,} passages in {report.seconds:.1f} s, "
        f"loading the models included. The index is {size / 1e6:.1f} MB."
    )

    need = estimate([Asked(q.id, q.question) for q in questions], pipeline)
    print(
        f"{len(questions)} questions: {need.calls} calls, about {need.tokens:,} input tokens to "
        f"{settings.llm.model}, at 4 characters a token.\nAn answer whose citations do not hold up "
        "is asked for again and adds to that. The usage cap is what limits a run."
        + search_note(settings)
    )
    if llm is None:
        print("Nothing was sent. Add --paid to measure the answers, or --fake to try the run.")
        return 0

    times = ask_all([q.question for q in questions], pipeline, llm)
    spreads = {part: Spread.of(getattr(times, part)) for part in ("retrieval", "answer", "total")}
    memory = {"process": process_peak(), "gpu": gpu_peaks()}
    save_json(
        args.out,
        {
            "setup": args.setup,
            "config": settings.model_dump(),
            "measured": datetime.now().astimezone().isoformat(timespec="seconds"),
            "stand_in": args.fake,
            "machine": _machine(pipeline),
            "models": {role: m.model_dump() for role, m in _models(pipeline).items()},
            "ingest": {
                "files": len(report.ingested),
                "skipped": len(report.skipped),
                "passages": report.chunks,
                "seconds": report.seconds,
            },
            "index_bytes": size,
            "questions": len(questions),
            "question_ids": [q.id for q in questions],
            "made_from": made_from,  # what the first run was, to tell which results these fit
            "failed": times.failed,
            "seconds_per_question": {part: s.model_dump() for part, s in spreads.items()},
            "peak_memory_bytes": memory,
            "repeat": {
                "tolerance": TOLERANCE,
                "passed": repeat.passed,
                "outside_pool": repeat.outside_pool,
                "changes": [c._asdict() for c in repeat.changes],
            },
        },
    )
    in_time = _show(spreads, memory, times, repeat)
    print(f"Saved in {args.out}")
    if args.fake:
        print("These come from stand-in models: they mean nothing.")
    return 0 if repeat.passed and in_time and not times.failed else 1


def _compared(runs: list[Path], settings: Settings) -> tuple[Repeat, dict[str, str]]:
    """How the two runs compare, and the fingerprints of what both were made from."""
    first, second = map(load_result, runs)
    for path, result in zip(runs, (first, second), strict=True):
        if result.config != settings:
            raise ValueError(
                f"{path} is not of {experiment_id(settings)} but of {result.experiment_id}, or "
                "has other settings"
            )
        if result.half != "tune":
            raise ValueError(f"{path} is of the held-out half, which is scored once and not twice")
    if runs[0].read_bytes() == runs[1].read_bytes():  # two runs never take the same time
        raise ValueError(f"{runs[0]} and {runs[1]} are the same run, so they show no repeat")
    return compare_repeats(*runs), first.made_from


def _show(spreads: dict[str, Spread], memory: dict, times: Times, repeat: Repeat) -> bool:
    print("\nSeconds for one question      mean  median   worst")
    for part, s in spreads.items():
        print(f"  {part:24}  {s.mean:6.2f}  {s.median:6.2f}  {s.worst:6.2f}")
    mean_in_time, in_time = (t <= TARGET_S for t in (spreads["total"].mean, spreads["total"].worst))
    unanswered = (
        f"{times.failed} of the {len(times.total)} questions got no answer; their time is counted."
        if times.failed
        else "Every question got an answer."
    )
    print(
        f"At most {TARGET_S:g} s on average: {'pass' if mean_in_time else 'MISS'}, and for the worst "
        f"question: {'pass' if in_time else 'MISS'}\n"
        f"{unanswered}\n"
        f"Peak memory of this process: {memory['process'] / 1e9:.2f} GB. A model server that runs "
        "apart from it is not in that."
    )
    for name, peak in memory["gpu"].items():
        print(f"Peak memory on {name}: {peak / 1e9:.2f} GB")
    print("\nThe two runs of this setup:")
    for c in repeat.changes:
        print(
            f"  {c.metric:26}  {c.first:.4f}  {c.second:.4f}  {c.relative:6.1%}  "
            f"{'pass' if c.passed else 'MISS'}"
        )
    print(f"Within {TOLERANCE:.0%}: {'pass' if repeat.passed else 'MISS'}")
    if n := repeat.outside_pool:
        print(
            f"{n} {'passage' if n == 1 else 'passages'} in the first 5 places of the second run, "
            "over all questions, had no label and counted as not relevant, so its figures may be "
            "too low."
        )
    else:
        print("All passages in the first 5 places of the second run have a label.")
    print()
    return in_time


if __name__ == "__main__":
    sys.exit(main())
