"""Build a search index from a folder of PDFs.

python scripts/ingest.py <folder> -o <index folder> [--config config/final.yaml]

The setup is the one that the web page starts from, config/final.yaml, unless another file is named:
a settings file, or a grid of one setup. serve.py has to be given the same one. No paid model is
called, and no key is needed.
"""

import argparse
import sys
from pathlib import Path

from mp4.asking import default_setup_file, load_setup
from mp4.experiment import experiment_id
from mp4.pipeline import IngestError, Pipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = default_setup_file(ROOT / "config")


def _print_skipped(skipped: dict[str, str]) -> None:
    if skipped:
        print(f"Skipped {len(skipped)}:")
        for name, reason in skipped.items():
            print(f"  {name}: {reason}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a search index from a folder of PDFs.")
    parser.add_argument("folder", type=Path, help="folder holding the PDFs")
    parser.add_argument("-o", "--output", type=Path, required=True, help="index folder to write")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="settings YAML, or a grid of one setup"
    )
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    try:
        Pipeline.check_output(args.output)  # before the slow work, not after it
    except ValueError as error:
        parser.error(str(error))

    paths = sorted(p for p in args.folder.iterdir() if p.suffix.lower() == ".pdf" and p.is_file())
    try:
        settings = load_setup(args.config)
        print(f"Setup: {experiment_id(settings)}, from {args.config}", flush=True)
        # An index does not depend on what orders the passages later, which may need a key.
        pipeline, report = Pipeline.ingest(paths, settings.changed(reranker={"model": None}))
        pipeline.save(args.output)
    except IngestError as error:
        print(f"Nothing was ingested from the {len(paths)} PDF files in {args.folder}.")
        _print_skipped(error.skipped)
        return 1
    # Wrong settings, a model that cannot be loaded, or an index that cannot be saved.
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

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
