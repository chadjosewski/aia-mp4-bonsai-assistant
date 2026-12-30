"""Answer the questions with one setup of a grid, and save the answers to be scored.

uv run python scripts/answer_questions.py config/experiments/grid.yaml SETUP -p data/papers/
    -q data/questions/ -l data/labels/ -o results/run-001/answers/ [--fake | --paid]
    [--half held_out | --not-covered FILE]

Without --fake or --paid nothing is sent: it prints what a paid run would send. The tuning half is
answered unless the held-out one is asked for, which only the setup that was scored on it may
answer. A GPT reranker's saved replies are used for both, so that an answer is written from the
passages that were scored. --not-covered reads a JSON list of questions, each with an "id" and a "question", that the
book does not answer, and asks each three times, search included. The same command continues a run that stopped.
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import yaml

from mp4.answers import (
    REPEATS,
    AnswerFile,
    Asked,
    answer_all,
    estimate,
    load_uncovered,
    prompt_fingerprints,
    search_note,
)
from mp4.base import BaseLLM
from mp4.embedding import EmbeddingCache
from mp4.experiment import experiment_id, load_grid
from mp4.heldout import refuse_unscored
from mp4.inputs import Inputs
from mp4.llm import CapReached, LLMError, MeterError, MissingKey, OpenAILLM, UsageMeter
from mp4.load import PdfError
from mp4.questions import FILES
from mp4.registry import with_stand_ins
from mp4.relevance import STAND_IN
from mp4.rerank import RerankError

ROOT = Path(__file__).resolve().parents[1]
USAGE_FILE = ROOT / "results" / "usage.json"  # the running total that the cap is checked against
CACHE = ROOT / "cache" / "embeddings"
REPLIES = ROOT / "cache" / "rerank"  # of a GPT reranker
GUARD = ROOT / "data" / "held-out-runs.json"

# The model gave out, but what was answered is saved and the run can go on.
_STOPPED = (CapReached, LLMError, MeterError, RerankError)


class _StandIn(BaseLLM):
    """Cites the first passages, declines now and then, and sometimes cites one that is not there."""

    def __init__(self):
        self._calls = 0

    def generate(self, prompt, system_prompt, temperature=None):
        raise NotImplementedError

    def structured(self, prompt, system_prompt, response_model, temperature=None):
        self._calls += 1
        passages = len(re.findall(r"^<passage number=", prompt, re.MULTILINE))
        cited = passages + 1 if self._calls % 20 in (10, 11) else self._calls % passages + 1
        return response_model.model_validate(
            {
                "answer": f"A stand-in answer [1], number {self._calls} [{cited}].",
                "covered": self._calls % 20 != 5,
            }
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("grid", type=Path, help="YAML file of the setups")
    parser.add_argument("setup", help="the name of one of them, as evaluate.py prints it")
    parser.add_argument("-p", "--papers", type=Path, required=True, help="folder of chapter PDFs")
    parser.add_argument("-q", "--questions", type=Path, required=True, help="folder of questions")
    parser.add_argument("-l", "--labels", type=Path, default=ROOT / "data" / "labels")
    parser.add_argument("-o", "--out", type=Path, required=True, help="folder for the answers")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--half", choices=list(FILES), default="tune")
    which.add_argument("--not-covered", type=Path, metavar="FILE", help="ask these instead")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="stand-in models, on stand-in labels")
    mode.add_argument("--paid", action="store_true", help="call the model in the settings")
    args = parser.parse_args(argv)
    if args.fake and args.half == "held_out":
        parser.error("the held-out half is not for a run without models")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("mp4.answers").setLevel(logging.INFO)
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
            f"Stopped: {error}\nWhat was answered is saved in {args.out}. "
            "The same command continues from there.",
            file=sys.stderr,
        )
    except (OSError, ValueError, RuntimeError, PdfError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped. The same command continues from there.", file=sys.stderr)
        return 130
    return 1


def _run(args: argparse.Namespace) -> int:
    grid = load_grid(args.grid)
    if args.fake:
        grid = with_stand_ins(grid)
    named = {experiment_id(s): s for s in grid}
    if args.setup not in named:
        raise ValueError(f"no setup is named {args.setup!r}: use one of {', '.join(named)}")
    settings, meter = named[args.setup], UsageMeter(USAGE_FILE)
    if args.half == "held_out":
        refuse_unscored(GUARD, args.setup)
    if args.fake:
        llm, model = _StandIn(), STAND_IN
    else:
        # Before the search's models, which are slow to load: a missing key should show at once.
        llm = OpenAILLM(settings.llm, meter) if args.paid else None
        model = settings.llm.model

    inputs = Inputs(
        args.papers,
        args.questions,
        args.labels,
        embed=None if args.fake else EmbeddingCache(CACHE).embed,
        stand_in=args.fake,
        paid=args.paid,
        meter=meter,
        # Asked three times to see whether it does the same again, so the search is made again too.
        replies=None if args.not_covered else REPLIES,
    )
    inputs.refuse_unrunnable([settings])
    questions = inputs.questions(args.half)
    if args.not_covered:
        uncovered = load_uncovered(args.not_covered)
        name = "not_covered"
        asked = [Asked(q.id, q.question, n) for q in uncovered for n in range(1, REPEATS + 1)]
    else:
        name, asked = args.half, [Asked(q.id, q.question) for q in questions]
    # The labels are what ties this search to the one that was measured.
    judged = inputs.labels([settings], args.half, questions)[settings.chunker.kind]
    pipeline = inputs.pipeline(settings, judged)
    need = estimate(asked, pipeline)
    print(
        f"{len(asked)} questions, up to {settings.top_k} passages each: {need.calls} calls, about "
        f"{need.tokens:,} input tokens to {settings.llm.model} from the start, at 4 characters a "
        "token.\nAn answer whose citations do not hold up is asked for again and adds to that. The "
        "usage cap is what limits a run." + search_note(settings)
    )
    if llm is None:
        print("Nothing was sent. Add --paid to get the answers, or --fake to try the run.")
        return 0

    found_by = inputs.made_from(settings, questions, judged)
    head = AnswerFile(
        setup=args.setup,
        config=settings,
        asked=name,
        made_from={
            **{
                k: found_by[k]
                for k in ("settings", "index", "models", "reranking")
                if k in found_by
            },
            **prompt_fingerprints(settings.llm, model),
        },
        expected=len(asked),
        answers=[],
    )
    path = args.out / f"{args.setup}.{name}.json"
    made = answer_all(asked, pipeline, llm, path=path, head=head)
    failed = [a for a in made if a.error is not None]
    declined = sum(a.declined for a in made)
    print(
        f"{len(made)} asked: {len(made) - declined - len(failed)} answered, {declined} declined, "
        f"{len(failed)} failed. Saved in {path}"
    )
    for a in failed:
        print(f"  {a.id} failed: {a.error}")
    if args.fake:
        print("These come from stand-in models: they mean nothing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
