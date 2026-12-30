"""Give the questions of one folder new answer keys, and save them in another.

uv run python scripts/apply_answer_key.py keys/*.json --corpus <corpus>
    --questions data/questions/v5 [-o data/questions/v6]

A key file is a list of {"id", "question", "key_points": [{"text", "section_id", "quote"}]}, written
by prompts/answer_key_rules_v2.md. Without -o the keys are only checked. Nothing here shows the
words of a question, because half of them are held out.
"""

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from mp4.answerkey import apply_keys, load_keys, problems, save
from mp4.render import approved, read_corpus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("keys", type=Path, nargs="+", help="JSON files with the new keys")
    parser.add_argument("--corpus", type=Path, required=True, help="the curated corpus folder")
    parser.add_argument("--questions", type=Path, required=True, help="the questions as they are")
    parser.add_argument("--review", type=Path, help="the review workbook")
    parser.add_argument("-o", "--out", type=Path, help="a new folder, kept out of git")
    args = parser.parse_args(argv)
    try:
        corpus = read_corpus(args.corpus, args.review)
        chosen = approved(corpus.sections, corpus.agent, corpus.author)
        questions, wrong = apply_keys(load_keys(args.keys), args.questions, chosen)
        print(f"{len(questions)} keys can be used, {len(wrong)} cannot.")
        for ident, reason in sorted(wrong.items()):
            print(f"  {ident}: {reason}")
        if wrong:
            return 1
        if args.out:
            save(questions, args.questions, args.out)
            print(f"Saved in {args.out}.")
    except ValidationError as error:
        print(f"Error: a file cannot be read: {problems(error)}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
