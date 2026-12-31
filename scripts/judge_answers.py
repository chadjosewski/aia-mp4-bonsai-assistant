"""Score saved answers from 1 to 5 with a model, and check the model against the author.

uv run python scripts/judge_answers.py ANSWERS.json -p data/papers/ -q data/questions/
    -o results/run-001/scores/ (--judge FILE [--paid] | --fake | --score SHEET)
    [--half held_out] [--sheet FILE] [--not-on SHEET ...]

--judge names a YAML file that says which model scores and where it runs, for example:

    model: the-name-the-server-uses
    base_url: http://127.0.0.1:8080/v1    # an SSH tunnel's end is on this computer too
    timeout_s: 600                        # how long to wait for one reply
    prompt: answer_judge_v1.md            # a file in prompts/; another needs a folder of its own
    reasoning_effort: medium              # for OpenAI only

The key comes from LOCAL_LLM_API_KEY. A server outside this computer's network, OpenAI included,
is refused unless --paid is given. The model that wrote the answers cannot score them.

--sheet also writes 20 answers for the author to score blind, and --score reads the filled sheet. It
shows both means and how far the two agree, and saves both sets of scores, without text, beside the
judge's as SETUP.HALF.author.json. A sheet holds text of the book, so keep it in data/spotcheck/,
which git ignores.

The 20 of the tuning half come from every level of the judge's scores. To check on 20 others, name
the earlier sheets with --not-on, both for --sheet and for --score. The 20 of the held-out half are
drawn at random from all of its answers but those that failed, so that the author's mean stands for
the half. With --sheet the judge's averages of that half are not printed: --score shows them.

Answers to questions that the book does not cover need no judge: for those it only counts how many
were declined.
"""

import argparse
import hashlib
import logging
import sys
from pathlib import Path

import yaml

from mp4.answers import AnswerFile, by_id, load_answers
from mp4.answersheet import read_answer_sheet, save_author, sheet_ids, write_answer_sheet
from mp4.base import BaseLLM
from mp4.config import is_hosted, load_judge_settings
from mp4.heldout import refuse_unscored
from mp4.inputs import Inputs
from mp4.judge import (
    CRITERIA,
    LEFT_OUT,
    MIN_AGREEMENT,
    MIN_UNCOVERED,
    PROMPT,
    PROMPTS,
    STAND_IN_JUDGE,
    TARGET,
    ScoreFile,
    Scores,
    agreement,
    declines,
    judge_all,
    load_scores,
    means,
    refuse_judge,
)
from mp4.llm import CapReached, LLMError, MeterError, MissingKey, OpenAILLM, UsageMeter
from mp4.load import PdfError
from mp4.questions import FILES
from mp4.relevance import STAND_IN
from mp4.spotcheck import refuse_existing

ROOT = Path(__file__).resolve().parents[1]
USAGE_FILE = ROOT / "results" / "usage.json"  # the running total that the cap is checked against

GUARD = ROOT / "data" / "held-out-runs.json"

# The model gave out, but what was scored is saved and the run can go on.
_STOPPED = (CapReached, LLMError, MeterError)


class _StandIn(BaseLLM):
    """Gives scores that depend on nothing but the message, to try a run without a model."""

    def generate(self, prompt, system_prompt, temperature=None):
        raise NotImplementedError

    def structured(self, prompt, system_prompt, response_model, temperature=None):
        digest = hashlib.sha256(prompt.encode()).digest()
        level = digest[0] % 5
        scores = {
            name: min(5, level + 1 + digest[n] % 2) for n, name in enumerate(CRITERIA, start=1)
        }
        return response_model.model_validate({**scores, "reasons": "A stand-in."})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("answers", type=Path, help="a file that answer_questions.py saved")
    parser.add_argument("-p", "--papers", type=Path, required=True, help="folder of chapter PDFs")
    parser.add_argument("-q", "--questions", type=Path, required=True, help="folder of questions")
    parser.add_argument("-o", "--out", type=Path, required=True, help="folder for the scores")
    parser.add_argument("--half", choices=list(FILES), default="tune")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--judge", type=Path, metavar="FILE", help="YAML file of the judge's model")
    mode.add_argument("--fake", action="store_true", help="stand-in scores, without a model")
    mode.add_argument("--score", type=Path, metavar="SHEET", help="compare this filled sheet")
    parser.add_argument("--paid", action="store_true", help="allow a judge on a hosted server")
    parser.add_argument("--sheet", type=Path, help="also write 20 blind answers to this .xlsx file")
    parser.add_argument(
        "--not-on",
        type=Path,
        nargs="+",
        action="extend",
        default=[],
        metavar="SHEET",
        help="earlier sheets, whose questions are left out",
    )
    args = parser.parse_args(argv)
    if args.paid and not args.judge:
        parser.error("--paid is for --judge")
    if args.sheet and not (args.judge or args.fake):
        parser.error("--sheet needs scores: use it with --judge or --fake")
    if args.not_on and not (args.sheet or args.score):
        parser.error("--not-on is for --sheet or --score")
    if args.not_on and args.half == "held_out":
        parser.error("--not-on is for the tuning half: the other's 20 are drawn from all answers")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("mp4.judge").setLevel(logging.INFO)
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
            f"Stopped: {error}\nWhat was scored is saved in {args.out}. "
            "The same command continues from there.",
            file=sys.stderr,
        )
    except ModuleNotFoundError as error:
        print(f"Error: {error}. Run `uv sync --extra pdf`.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, PdfError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped. The same command continues from there.", file=sys.stderr)
        return 130
    return 1


def _run(args: argparse.Namespace) -> int:
    answers = load_answers(args.answers)
    if answers.asked == "not_covered":
        return _count_declines(answers)
    if answers.asked != args.half:
        raise ValueError(
            f"{args.answers} answers the {answers.asked} half: name it with --half to score it"
        )
    if answers.asked == "held_out":
        refuse_unscored(GUARD, answers.config)
    earlier = sheet_ids(args.not_on)
    path = args.out / f"{answers.setup}.{answers.asked}.scores.json"
    if args.score:
        scores = load_scores(path)
        judged, author = read_answer_sheet(args.score, scores, answers, leave_out=earlier)
        kept = path.with_name(f"{answers.setup}.{answers.asked}.author.json")
        save_author(kept, scores, author)
        if answers.asked == "held_out":  # kept back when the sheet was written
            _show(scores)
        passed = _compare(scores, judged, author)
        print(f"Both sets of scores are saved in {kept}")
        return 0 if passed else 1
    if not (args.judge or args.fake):
        raise ValueError("name the judge's settings with --judge, or add --fake to try the run")
    if args.sheet:
        refuse_existing(args.sheet)
    if args.fake:
        llm, model, server = _StandIn(), STAND_IN_JUDGE, None
        prompt = PROMPT
        refuse_judge(answers, model)
    else:
        judge = load_judge_settings(args.judge)
        model, server = judge.model, judge.base_url
        prompt = PROMPTS / judge.prompt
        refuse_judge(answers, model)
        if is_hosted(server) and not args.paid:
            raise ValueError(
                f"the judge runs on {server or 'OpenAI'}, which may be a paid service: add --paid "
                "to allow it. A server of your own is named by its address, as in "
                "http://127.0.0.1:8080/v1"
            )
        # The judge asks again itself, so a server that hangs is not waited for 3 x 3 times.
        llm = OpenAILLM(
            judge,
            UsageMeter(USAGE_FILE),
            timeout_s=judge.timeout_s,
            resends=0,
            reasoning_effort=judge.reasoning_effort,
        )
        if (
            judge.base_url is None and judge.reasoning_effort
        ):  # another effort gives other scores, so it is saved with them
            model = f"{model}, reasoning effort {judge.reasoning_effort}"

    stand_in = answers.made_from["models"] == STAND_IN
    # The labels are not needed here: each passage is checked against the saved answer instead.
    inputs = Inputs(args.papers, args.questions, ROOT / "data" / "labels", stand_in=stand_in)
    questions = inputs.questions(args.half)
    chunks = by_id(inputs.chunks(answers.config))
    scores = judge_all(
        answers, questions, chunks, llm, path=path, model=model, base_url=server, prompt=prompt
    )
    _show(scores, blind=bool(args.sheet) and answers.asked == "held_out")
    print(f"Saved in {path}")
    if args.fake:
        print("These come from a stand-in: the scores mean nothing.")
    if scores.unscored:
        no_sheet = " No sheet was written." if args.sheet else ""
        print(f"The same command asks for the missing scores again.{no_sheet}", file=sys.stderr)
        return 1
    if args.sheet:
        write_answer_sheet(args.sheet, scores, answers, questions, chunks, leave_out=earlier)
        half = "--half held_out " if answers.asked == "held_out" else ""
        again = f" --not-on {' '.join(map(str, args.not_on))}" if args.not_on else ""
        print(
            f"Answers to score are in {args.sheet}. Compare them with {half}--score {args.sheet}"
            f"{again}"
        )
    return 0


def _by_rule(scores: ScoreFile, source: str) -> list[str]:
    return [s.id for s in scores.scores if s.source == source]


def _show(scores: ScoreFile, blind: bool = False) -> None:
    """What the judge gave. `blind` keeps back what the author should not know before scoring."""
    if failed := _by_rule(scores, "failed"):
        left_out = " and not in the sheet" if blind else ""
        print(f"{len(failed)} failed, so 1 on everything{left_out}: {', '.join(failed)}")
    if not blind and (declined := _by_rule(scores, "declined")):
        print(
            f"{len(declined)} declined, though in the book, so 1 on everything: "
            f"{', '.join(declined)}"
        )
    if count := sum(s.score.reasons == LEFT_OUT for s in scores.scores):
        print(f"{count} reasons quoted the book and were left out. Their scores stay.")
    if blind:
        print(
            "The judge's averages, and what was declined, are not shown, so that the author can "
            "score blind. They are in the file, and come with --score."
        )
    elif made := scores.averages:
        print(f"Averages over {made.scored} of {made.answers} answers (target: above {TARGET}):")
        for name, mean in made.means.items():
            passed = "pass" if made.above_target[name] else "MISS"
            print(f"  {name.replace('_', ' '):16} {mean:.3f}  {passed}")
    for ident, why in scores.unscored.items():
        print(f"No scores for {ident}: {why}", file=sys.stderr)
    print("These are not a result until the judge agrees with the author's blind scores.")


def _compare(scores: ScoreFile, judged: dict[str, Scores], author: dict[str, Scores]) -> bool:
    found = agreement(judged, author)
    print(
        f"The means of the author and of {scores.judge} on the same {found['answers']} answers "
        f"(target: above {TARGET}):\n  {'':16} author  judge"
    )
    given = means(author.values())
    for name, mean in means(judged.values()).items():
        print(f"  {name.replace('_', ' '):16} {given[name]:6.3f}  {mean:.3f}")
    if scores.asked == "held_out":
        failed = _by_rule(scores, "failed")
        but = f", but for the {len(failed)} that failed ({', '.join(failed)})" if failed else ""
        print(f"They were drawn at random from all answers of the half{but}.")
    else:
        print(
            "They were taken from every level of the judge's scores, so these are not the means of "
            "the half: compare them only with each other."
        )
    if declined := sorted(judged.keys() & set(_by_rule(scores, "declined"))):
        print(f"A rule and not the judge gave 1 to what was declined: {', '.join(declined)}")
    print(
        f"How far they agree (each share at least {MIN_AGREEMENT:.2f}):\n"
        f"  {'':16} within 1 point  same side of {TARGET}"
    )
    for name, shares in found["shares"].items():
        cells = [f"{s:.3f} {'pass' if s >= MIN_AGREEMENT else 'MISS'}" for s in shares.values()]
        print(f"  {name.replace('_', ' '):16} {cells[0]:14}  {cells[1]}")
    print(f"The judge {'agrees' if found['passed'] else 'does NOT agree'} with the author.")
    return found["passed"]


def _count_declines(answers: AnswerFile) -> int:
    found = declines(answers)
    print(
        f"{found.declined} of {found.questions} questions that the book does not answer were "
        f"declined every time: {'pass' if found.passed else 'MISS'}"
    )
    if found.questions < MIN_UNCOVERED:
        print(f"  The check needs at least {MIN_UNCOVERED} questions.")
    for ident, what in found.wrong.items():
        print(f"  {ident}: {what}")
    return 0 if found.passed else 1


if __name__ == "__main__":
    sys.exit(main())
