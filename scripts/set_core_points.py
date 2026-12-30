"""Mark the core points of every question: a passage counts as relevant if it states one of them.

uv run python scripts/set_core_points.py picks.json --questions data/questions/v8
    -o data/questions/v9

The picks are a list of {"id", "core": [four numbers of key points, from 1]}. They are made from the
questions and their key points alone, before any search is scored. Nothing here shows the words of a
question, because half of them are held out.
"""

import argparse
import sys
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from mp4.answerkey import Core, mark_core, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("picks", type=Path)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("-o", "--out", type=Path, required=True, help="a new folder")
    args = parser.parse_args(argv)
    try:
        picks = TypeAdapter(list[Core]).validate_json(args.picks.read_bytes())
        mark_core(args.questions, picks, args.out)
    except ValidationError as error:
        print(f"Error: a file cannot be read: {problems(error)}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"{len(picks)} questions saved in {args.out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
