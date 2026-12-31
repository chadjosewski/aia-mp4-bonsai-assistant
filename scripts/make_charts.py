"""Draw the charts from saved results.

uv run python scripts/make_charts.py results/ -o results/charts/ [--run run-001]

Reads only what one earlier run saved, its answers, scores and performance.json included, and calls
no model. A chart whose files are missing or do not fit together is not drawn, and the exit code is
then 1. The answer scores and the time of a whole question are those of the setup that the trials
end with, whatever --setup says: it only makes sure which one that is.
"""

import argparse
import sys
from pathlib import Path

import yaml

from mp4.charts import GRID, TRIALS, ChartsRefused, make_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="folder of the saved results")
    parser.add_argument("-o", "--out", type=Path, required=True, help="folder for the charts")
    parser.add_argument("--run", help="the folder in it with the grid's results, if there are more")
    parser.add_argument("--setup", help="the setup that the trials should end with")
    parser.add_argument("--grid", type=Path, default=GRID, help="the grid file that was run")
    parser.add_argument("--trials", type=Path, default=TRIALS, help="the trials file that was run")
    parser.add_argument("--log", type=Path, help="the ITERATION_LOG.md that the run wrote in")
    parser.add_argument("--notice", type=Path, help="the NOTICE.md beside the PDFs that were used")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a redirected Windows stream is not UTF-8
            stream.reconfigure(errors="replace")
    code = 0
    try:
        made = make_all(
            args.results, args.out, run=args.run, setup=args.setup,
            grid=args.grid, trials=args.trials, log=args.log, notice=args.notice,
        )  # fmt: skip
    except ChartsRefused as error:
        print(error, file=sys.stderr)
        made, code = error.made, 1
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for path in made:
        print(path)
    return code


if __name__ == "__main__":
    sys.exit(main())
