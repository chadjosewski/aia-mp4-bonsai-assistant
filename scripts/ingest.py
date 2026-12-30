"""Build a search index from a folder of PDFs.

python scripts/ingest.py <folder> -o <index folder> [--config config/baseline.yaml]
"""

import argparse
import sys
from pathlib import Path

from mp4.config import load_settings
from mp4.llm import MissingKey, UsageMeter
from mp4.pipeline import IngestError, Pipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "baseline.yaml"
USAGE_FILE = ROOT / "results" / "usage.json"


def _print_skipped(skipped: dict[str, str]) -> None:
    if skipped:
        print(f"Skipped {len(skipped)}:")
        for name, reason in skipped.items():
            print(f"  {name}: {reason}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a search index from a folder of PDFs.")
    parser.add_argument("folder", type=Path, help="folder holding the PDFs")
    parser.add_argument("-o", "--output", type=Path, required=True, help="index folder to write")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings YAML")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    try:
        Pipeline.check_output(args.output)  # before the slow work, not after it
    except ValueError as error:
        parser.error(str(error))

    paths = sorted(p for p in args.folder.iterdir() if p.suffix.lower() == ".pdf" and p.is_file())
    try:
        pipeline, report = Pipeline.ingest(
            paths, load_settings(args.config), meter=UsageMeter(USAGE_FILE)
        )
    except IngestError as error:
        print(f"Nothing was ingested from the {len(paths)} PDF files in {args.folder}.")
        _print_skipped(error.skipped)
        return 1
    except (MissingKey, RuntimeError) as error:  # the reranker's package or key is not there
        print(f"Error: {error}", file=sys.stderr)
        return 1
    pipeline.save(args.output)

    print(
        f"Ingested {len(report.ingested)} files, {report.chunks} chunks, in {report.seconds:.1f} s"
    )
    for name in report.ingested:
        print(f"  {name}")
    _print_skipped(report.skipped)
    print(f"Index saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
