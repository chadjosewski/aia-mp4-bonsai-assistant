"""Ask questions of a built index and get answers with their sources.

python scripts/serve.py -i <index folder> [--config config/baseline.yaml] [-q "question"]
"""

import argparse
import logging
import sys
from pathlib import Path

try:  # these take seconds to import, and Ctrl-C meanwhile should be as quiet as later
    import yaml

    from mp4.answer import AnswerError, answer
    from mp4.config import load_settings
    from mp4.llm import CapReached, LLMError, MeterError, OpenAILLM, UsageMeter
    from mp4.pipeline import IndexMismatch, Pipeline
    from mp4.schemas import QAResponse
except KeyboardInterrupt:
    raise SystemExit(130) from None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "baseline.yaml"
USAGE_FILE = ROOT / "results" / "usage.json"  # the running total that the cap is checked against

# What can go wrong for reasons the person asking can act on: shown as one line, not a traceback.
_EXPECTED = (AnswerError, CapReached, IndexMismatch, LLMError, MeterError, OSError, ValueError,
             KeyError, RuntimeError, yaml.YAMLError)  # fmt: skip


def _show(response: QAResponse) -> None:
    print(response.answer)
    if response.citations:
        print("\nSources:")
        for c in response.citations:
            print(f"[{c.number}] {c.source}, page {c.page_number}: {c.text_snippet}")


def _ask(question: str, pipeline: Pipeline, llm) -> bool:
    try:
        _show(answer(question, pipeline, llm))
    except _EXPECTED as error:
        print(f"Error: {error}", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    try:
        return _run(argv)
    except KeyboardInterrupt:  # stopping is not a failure to explain
        return 130


def _run(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(description="Answer questions from a built index.")
    parser.add_argument("-i", "--index", type=Path, required=True, help="index folder to search")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings YAML")
    parser.add_argument("-q", "--question", help="ask one question and exit")
    args = parser.parse_args(argv)
    # Instructor logs each failed call; the failure is already reported here.
    logging.getLogger("instructor").setLevel(logging.CRITICAL)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a redirected Windows stream is not UTF-8
            stream.reconfigure(errors="replace")

    try:
        settings = load_settings(args.config)
        # Before the index, whose models are slow to load: a missing key should show at once.
        meter = UsageMeter(USAGE_FILE)
        llm = OpenAILLM(settings.llm, meter)
        pipeline = Pipeline.load(args.index, settings, meter)
    except _EXPECTED as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.question is not None:
        return 0 if _ask(args.question, pipeline, llm) else 1
    print("Ask a question, or press Ctrl-D (Ctrl-Z then Enter on Windows) to stop.")
    while True:
        try:
            question = input("\n> ")
            _ask(question, pipeline, llm)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0


if __name__ == "__main__":
    sys.exit(main())
