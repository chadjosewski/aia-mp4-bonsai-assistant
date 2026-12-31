"""Ask questions of a built index and get answers with their sources.

python scripts/serve.py -i <index folder> [--config config/final.yaml] [-q "question"]

The setup is the one that the web page starts from, config/final.yaml, unless another file is named:
a settings file, or a grid of one setup. The index has to be built with the same one. Each question
is paid for, unless the models run on this computer or its network. The input tokens are counted in
local/usage.json, up to the limit in config/usage.yaml.
"""

import argparse
import logging
import sys
from pathlib import Path

try:  # these take seconds to import, and Ctrl-C meanwhile should be as quiet as later
    from mp4.answer import AnswerError, answer
    from mp4.asking import default_setup_file, load_setup, open_meter
    from mp4.config import is_hosted
    from mp4.experiment import experiment_id
    from mp4.llm import CapReached, LLMError, MeterError, OpenAILLM
    from mp4.pipeline import IndexMismatch, Pipeline
    from mp4.registry import has_hosted_reranker
    from mp4.schemas import QAResponse
except KeyboardInterrupt:
    raise SystemExit(130) from None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = default_setup_file(ROOT / "config")
USAGE_FILE = ROOT / "local" / "usage.json"  # what the page and this script have sent, together
LIMIT_FILE = ROOT / "config" / "usage.yaml"

# What can go wrong for reasons the person asking can act on: shown as one line, not a traceback.
_EXPECTED = (AnswerError, CapReached, IndexMismatch, LLMError, MeterError, OSError, ValueError,
             KeyError, RuntimeError)  # fmt: skip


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
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="settings YAML, or a grid of one setup"
    )
    parser.add_argument("-q", "--question", help="ask one question and exit")
    args = parser.parse_args(argv)
    # Instructor logs each failed call; the failure is already reported here.
    logging.getLogger("instructor").setLevel(logging.CRITICAL)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a redirected Windows stream is not UTF-8
            stream.reconfigure(errors="replace")

    try:
        settings = load_setup(args.config)
        print(f"Setup: {experiment_id(settings)}, from {args.config}", flush=True)
        # Before the index, whose models are slow to load: a missing key should show at once.
        meter = open_meter(USAGE_FILE, LIMIT_FILE)
        llm = OpenAILLM(settings.llm, meter)
        if is_hosted(settings.llm.base_url) or has_hosted_reranker(settings):
            print(
                f"Each question is paid for. Input tokens sent so far: {meter.input_tokens:,} of "
                f"{meter.max_input_tokens:,}, counted in {USAGE_FILE}. "
                f"The limit is set in {LIMIT_FILE}.",
                flush=True,
            )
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
