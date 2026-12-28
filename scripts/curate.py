"""Curate the book into sections for review.

uv run python scripts/curate.py <book folder> -o data/curation/ [--batches cache/review]
"""

import argparse
import json
import subprocess
from pathlib import Path

from mp4.curate import batches, curate, render_batch, summarize


def _commit(book: Path) -> str | None:
    # Only the folder's own repository counts: an enclosing one would name the wrong commit.
    if not (book / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(book), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("book", type=Path, help="folder holding mkdocs.yml")
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--batches", type=Path, help="also write review batches to this folder")
    parser.add_argument("--commit", help="the book's commit, when the folder is not a repository")
    args = parser.parse_args(argv)
    commit = args.commit or _commit(args.book)
    if not commit:
        parser.error("the book folder is not a git repository; give --commit")

    sections = curate(args.book)
    summary = summarize(args.book, sections, commit)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "sections.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for section in sections:
            handle.write(json.dumps(section.model_dump(), ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{summary['edition']}: {summary['sections']} sections, {summary['words']} words")

    if args.batches:
        args.batches.mkdir(parents=True, exist_ok=True)
        for stale in args.batches.glob("batch-*.md"):
            stale.unlink()
        groups = batches(sections)
        for number, group in enumerate(groups, 1):
            (args.batches / f"batch-{number:02}.md").write_text(
                render_batch(group), encoding="utf-8"
            )
        print(f"{len(groups)} batches in {args.batches}")


if __name__ == "__main__":
    main()
