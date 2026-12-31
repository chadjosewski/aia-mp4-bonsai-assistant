"""Six charts from saved results, each with a line of alt text.

Every number comes from a file that one run saved. A chart whose files are missing or do not fit
together is refused by name rather than drawn in part, and no held-out figure is ever read into one.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from functools import cached_property
from pathlib import Path

import yaml
from matplotlib import style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from pydantic import BaseModel, ValidationError

from .answers import AnswerFile, load_answers
from .config import Settings
from .experiment import (
    METRICS,
    ExperimentResult,
    ModelUse,
    best,
    experiment_id,
    load_grid,
    load_result,
    rank,
)
from .files import save_text
from .improve import (
    Decision,
    Trial,
    improve,
    kept_setup,
    load_trials,
    log_difference,
    logged,
    trials_with_stand_ins,
    with_change,
)
from .judge import (
    CRITERIA,
    OVERALL,
    STAND_IN_JUDGE,
    TARGET,
    ScoreFile,
    answer_hash,
    load_scores,
)
from .performance import Spread
from .registry import with_stand_ins
from .relevance import STAND_IN

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "config" / "experiments" / "grid.yaml"
TRIALS = ROOT / "config" / "experiments" / "trials.yaml"
LOG = ROOT / "ITERATION_LOG.md"
# The notice beside the PDFs names the book's edition, which no saved result does.
NOTICES = (ROOT / "data" / "papers" / "NOTICE.md", ROOT / "data" / "sample" / "NOTICE.md")

# Each metric has to be above its target. A question has to take no longer than TARGET_S.
TARGETS = {"ndcg@5": 0.75, "mrr": 0.70, "recall@5": 0.80, "precision@5": 0.60}
TARGET_S = 5.0
_NAMES = {"ndcg@5": "NDCG@5", "mrr": "MRR", "recall@5": "Recall@5", "precision@5": "Precision@5"}

# Narrow enough to go on a page as it is, so that 9 points stay 9 points.
_WIDTH, _DPI = 7.5, 160
_WARNING = "STAND-IN DATA, made without models: these figures mean nothing"
_BLUE, _ORANGE, _GREY, _INK = "#2a78d6", "#c2540a", "#8a8984", "#222220"


class ChartsRefused(ValueError):
    """Some charts could not be drawn. The others were, and are listed in `made`."""

    def __init__(self, refused: dict[str, str], made: list[Path]):
        self.refused, self.made = refused, made
        super().__init__("\n".join(f"{name} was not drawn: {why}" for name, why in refused.items()))


class _Measurement(BaseModel):
    """What scripts/measure_performance.py saves, as far as a chart shows it."""

    setup: str
    config: Settings
    stand_in: bool
    machine: dict[str, str | int]
    models: dict[str, ModelUse]
    questions: int
    question_ids: list[str]
    made_from: dict[str, str]
    failed: int
    seconds_per_question: dict[str, Spread]


class _Unreadable(ValueError):
    """A file that is not there or does not load."""


def _shown(path: Path, results: Path) -> str:
    """A name for the file that says nothing about where on this computer it is."""
    for base in (results, ROOT):
        if path.resolve().is_relative_to(base.resolve()):
            return path.resolve().relative_to(base.resolve()).as_posix()
    return path.name


def _require(name: str, held: Mapping, *keys: str) -> None:
    if missing := [key for key in keys if key not in held]:
        raise ValueError(f"{name} has no {', '.join(missing)}")


def _why(error: Exception) -> str:
    """The reason in one line. An error's own text can hold a full path, or no file name at all."""
    if isinstance(error, OSError):
        about = f": {Path(error.filename).name}" if error.filename else ""
        return f"{error.strerror or type(error).__name__}{about}"
    if isinstance(error, yaml.MarkedYAMLError) and error.problem_mark:
        return f"{error.problem}, in line {error.problem_mark.line + 1}"
    if isinstance(error, ValidationError):
        first = error.errors()[0]
        return f"{'.'.join(map(str, first['loc']))}: {first['msg']}".removeprefix(": ")
    return str(error).splitlines()[0]


def _read[T](path: Path, name: str, loader: Callable[[Path], T]) -> T:
    if not path.is_file():
        raise _Unreadable(f"missing file: {name}")
    try:
        return loader(path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise _Unreadable(f"{name} does not load: {_why(error)}") from error


# --- The saved files


class _Source:
    """The files behind the charts, each read when a chart first needs it."""

    def __init__(
        self,
        root: Path,
        run: str | None,
        setup: str | None,
        grid: Path,
        trials: Path,
        log: Path | None,
        edition: str,
    ):
        self.root, self.run, self.setup, self.edition = Path(root), run, setup, edition
        self.grid_file, self.trials_file, self.log_file = Path(grid), Path(trials), log
        self._marked = False  # set by any result that says it is made up
        self._results: dict[str, ExperimentResult] = {}

    def shown(self, path: Path) -> str:
        return _shown(path, self.root)

    def _load[T](self, path: Path, loader: Callable[[Path], T]) -> T:
        return _read(path, self.shown(path), loader)

    @cached_property
    def _both_grids(self) -> tuple[list[Settings], list[Settings]]:
        """The grid's setups, and the stand-ins for them."""
        real = self._load(self.grid_file, load_grid)
        return real, with_stand_ins(real)

    @cached_property
    def folder(self) -> Path:
        """The run's own folder. All that is drawn comes from it."""
        if self.run is not None:
            if not (self.root / self.run).is_dir():
                raise ValueError(f"the results have no folder {self.run}")
            return self.root / self.run
        setups = [s for grid in self._both_grids for s in grid]

        def holds_results(folder: Path) -> bool:
            return any((folder / f"{experiment_id(s)}.json").is_file() for s in setups)

        if holds_results(self.root):
            return self.root
        found = sorted(p for p in self.root.glob("run-*") if holds_results(p))
        if len(found) > 1:
            names = ", ".join(p.name for p in found)
            raise ValueError(f"the results have several runs ({names}): name one with --run")
        return found[0] if found else self.root

    @cached_property
    def _names_stand_ins(self) -> bool:
        # A run without models names other embedders, so its files tell it from a real one.
        real, stand = ({experiment_id(s) for s in grid} for grid in self._both_grids)
        return any((self.folder / f"{i}.json").is_file() for i in stand - real)

    @property
    def marked(self) -> bool:
        """Whether what was read so far is stand-in data."""
        return self._marked or self._names_stand_ins

    def _result(self, setup: Settings) -> ExperimentResult:
        path = self.folder / f"{experiment_id(setup)}.json"
        name, result = self.shown(path), self._load(path, load_result)
        if result.half != "tune":
            raise ValueError(f"{name} holds a held-out result, which is not charted")
        if result.config != setup:
            raise ValueError(f"{name} was made with other settings than the grid and trials give")
        if not result.query_results:
            raise ValueError(f"{name} holds no questions")
        _require(name, result.metrics, *METRICS)
        _require(name, result.latency_ms, "median", "p95")
        self._marked |= result.made_from.get("models") == STAND_IN
        self._results[experiment_id(setup)] = result
        return result

    @cached_property
    def grid(self) -> list[ExperimentResult]:
        """The grid's results, best first."""
        real, stand = self._both_grids
        results = [self._result(s) for s in (stand if self._names_stand_ins else real)]
        _comparable(results)
        return rank(results)

    @cached_property
    def _trials(self) -> list[Trial]:
        trials = self._load(self.trials_file, load_trials)
        return trials_with_stand_ins(trials) if self._names_stand_ins else trials

    @cached_property
    def decisions(self) -> list[Decision]:
        """What the trials decided, worked out again from their saved results as the run did."""

        def score(setup: Settings) -> ExperimentResult:
            result = self._result(setup)
            _comparable([best(self.grid), result])
            return result

        return improve(best(self.grid), self._trials, score)

    @cached_property
    def logged_decisions(self) -> list[Decision]:
        """The decisions, once they are found to be those that the run wrote down."""
        decisions, run = self.decisions, self.folder.resolve().name
        path = self.log_file or (self.folder / LOG.name if self.marked else LOG)
        if self.marked and not path.is_file():
            return decisions
        name = self.shown(path)
        rows = self._load(path, lambda p: logged(p, run))
        if not rows:
            if self.marked:
                return decisions
            raise ValueError(f"{name} has no row for {run}, so what the trials decided is not sure")
        if differs := log_difference(rows, run, decisions):
            raise ValueError(f"{name} tells the trials of {run} otherwise: {differs}")
        return decisions

    @cached_property
    def sweep(self) -> list[ExperimentResult]:
        """The hybrid search of the best setup at each weight that the trials try, lowest first."""
        base = best(self.grid)
        setups = [
            with_change(base.config, t) for t in self._trials if "retriever.alpha" in t.change
        ]
        unique = {experiment_id(s): s for s in setups}
        if len(unique) < 2:
            raise ValueError(f"{self.shown(self.trials_file)} tries fewer than two weights")
        results = [self._result(s) for s in unique.values()]
        _comparable([base, *results])
        return sorted(results, key=lambda r: r.config.retriever.alpha)

    @cached_property
    def final(self) -> ExperimentResult:
        """The search results of the setup that the trials end with."""
        try:
            name = kept_setup(best(self.grid), self.decisions)
        except ValueError as error:
            raise ValueError(f"which setup the trials end with is not known: {error}") from error
        if self.setup not in (None, name):
            raise ValueError(
                f"--setup names {self.setup}, and the trials end with {name}: only that one is shown"
            )
        return self._results[name]

    def _of_final(self, ending: str) -> Path:
        """The run's file about the final setup: in its folder, or in one within that."""
        name = self.final.experiment_id

        def found(pattern: str) -> list[Path]:
            within = (p for p in self.folder.glob(f"*/{pattern}") if p.parent.name[:4] != "run-")
            return sorted([*self.folder.glob(pattern), *within])

        paths = found(f"{name}{ending}")
        if len(paths) > 1:
            raise ValueError(f"several files for one setup: {', '.join(map(self.shown, paths))}")
        if paths:
            return paths[0]
        where = "the results" if self.folder == self.root else self.shown(self.folder)
        others = ", ".join(map(self.shown, found(f"*{ending}")))
        raise ValueError(
            f"missing file: no {name}{ending} in {where}, and {name} is what the trials end with"
            + (f". There is only {others}" if others else "")
        )

    def _refuse_other_setup(self, name: str, setup: str) -> None:
        if setup != self.final.experiment_id:
            raise ValueError(
                f"{name} is of {setup}, and the trials end with {self.final.experiment_id}"
            )

    def _refuse_other_questions(self, name: str, ids: Sequence[str]) -> None:
        searched = [q.id for q in self.final.query_results]
        if len(ids) != len(searched):
            raise ValueError(
                f"{name} is of {len(ids)} questions, and the search results of {len(searched)}"
            )
        if set(ids) != set(searched):
            other = min(set(ids) - set(searched) or set(searched) - set(ids))
            raise ValueError(
                f"{name} is of other questions than the search results: only one of them has {other}"
            )

    def _refuse_other_origin(
        self, name: str, config: Settings, made_from: Mapping[str, str], parts: Sequence[str]
    ) -> None:
        final = self.final
        if "reranking" in final.made_from:  # only a setup with a GPT reranker has rules for it
            parts = (*parts, "reranking")
        now, then = _flat(config), _flat(final.config)
        if other := [
            f"{key} {now[key]} and not {then[key]}" for key in now if now[key] != then[key]
        ]:
            raise ValueError(
                f"{name} was made with other settings than the search results of "
                f"{final.experiment_id}: {', '.join(other)}"
            )
        # What a file does not say is refused like what it says otherwise.
        if other := [p for p in parts if made_from.get(p, "") != final.made_from.get(p)]:
            raise ValueError(
                f"{name} was made from other {', '.join(other)} than the search results of "
                f"{final.experiment_id}"
            )

    @cached_property
    def scores(self) -> ScoreFile:
        """The scores of the final setup's answers, held to those answers and its search."""
        path = self._of_final(".tune.scores.json")
        name, file = self.shown(path), self._load(path, load_scores)
        self._refuse_other_setup(name, file.setup)
        if file.asked != "tune":
            raise ValueError(f"{name} is of the held-out half, which is not charted")
        made = file.averages
        if made is None or made.scored < made.answers:
            scored = 0 if made is None else made.scored
            expected = len(file.scores) + len(file.unscored) if made is None else made.answers
            raise ValueError(
                f"{name} has scores for {scored} of {expected} answers: finish judging first"
            )
        _require(name, made.means, *CRITERIA, OVERALL)
        _require(name, made.above_target, *CRITERIA, OVERALL)
        self._refuse_other_questions(name, [s.id for s in file.scores])
        answers = self._answers()
        given = {a.id: answer_hash(a) for a in answers.answers}
        if other := [s.id for s in file.scores if s.made_from.get("answer") != given[s.id]]:
            raise ValueError(
                f"{name} scores other answers than the run's saved ones, that to {other[0]} first"
            )
        return file

    def _answers(self) -> AnswerFile:
        path = self._of_final(".tune.json")
        name, file = self.shown(path), self._load(path, load_answers)
        self._refuse_other_setup(name, file.setup)
        if file.asked != "tune":
            raise ValueError(f"{name} is of the held-out half, which is not charted")
        self._refuse_other_questions(name, [a.id for a in file.answers])
        # An answer depends on the passages and not on their labels, so its file names no labels.
        self._refuse_other_origin(
            name, file.config, file.made_from, ("settings", "index", "models")
        )
        return file

    @cached_property
    def measurement(self) -> _Measurement:
        """The times of whole questions with the final setup."""
        final = self.final
        path = self.folder / "performance.json"
        name = self.shown(path)
        measured = self._load(path, lambda p: _Measurement.model_validate_json(p.read_bytes()))
        _require(name, measured.seconds_per_question, "retrieval", "answer", "total")
        self._refuse_other_setup(name, measured.setup)
        if measured.questions != len(final.query_results):
            raise ValueError(
                f"{name} is of {measured.questions} questions, and the search results of "
                f"{len(final.query_results)}"
            )
        self._refuse_other_questions(name, measured.question_ids)
        parts = ("settings", "questions", "labels", "index", "models")
        self._refuse_other_origin(name, measured.config, measured.made_from, parts)
        for role, use in measured.models.items():
            before = final.models.get(role)
            if before is None or before.revision != use.revision:
                raise ValueError(f"{name} was measured with another revision of the {role}")
        return measured


def _flat(settings: Settings) -> dict[str, object]:
    """Each value of the settings under its name, as in "retriever.alpha"."""
    flat = {}
    for section, values in settings:  # not a dump, which leaves out a document weight of 0
        if isinstance(values, BaseModel):
            flat |= {f"{section}.{name}": value for name, value in values}
        else:
            flat[section] = values
    return flat


def _comparable(results: Sequence[ExperimentResult]) -> None:
    """Refuse results that would be drawn side by side although they do not compare."""
    first = results[0]
    labels: dict[str, str | None] = {}
    revisions: dict[str, str | None] = {}
    for result in results:
        names = f"{first.experiment_id} and {result.experiment_id}"
        if result.made_from.get("questions") != first.made_from.get("questions"):
            raise ValueError(f"{names} were scored with other questions")
        if len(result.query_results) != len(first.query_results):
            raise ValueError(f"{names} differ in the number of questions")
        kind, now = result.config.chunker.kind, result.made_from.get("labels")
        if labels.setdefault(kind, now) != now:
            raise ValueError(f"{result.experiment_id} was scored with other labels than its like")
        for use in result.models.values():
            if revisions.setdefault(use.name, use.revision) != use.revision:
                raise ValueError(f"{result.experiment_id} used another revision of {use.name}")


# --- Drawing


def _wrap(text: str, width: int) -> str:
    """Broken at spaces, hyphens and slashes, so that a long name is kept whole."""
    lines = [""]
    for piece in re.findall(r"[^\s/-]*[\s/-]|[^\s/-]+$", text):
        if lines[-1] and len(lines[-1]) + len(piece.rstrip()) > width:
            lines.append("")
        lines[-1] += piece
    return "\n".join(line.rstrip() for line in lines)


def _figure(
    height: float, title: str, about: str, notes: Sequence[str], source: _Source, stand_in: bool
) -> Figure:
    figure = Figure(figsize=(_WIDTH, height), dpi=_DPI, layout="constrained")
    FigureCanvasAgg(figure)
    lines = [about, f"book edition {source.edition}"]
    if stand_in:
        lines.insert(0, _WARNING)
    top, gap = 1.0, 0.05  # where the next text starts, and the inches between two
    for text, width, weight in ((title, 68, "bold"), ("\n".join(lines), 82, "normal")):
        filled = "\n".join(textwrap.fill(line, width) for line in text.split("\n"))
        drawn = figure.text(
            0.01, top - gap / height, filled, va="top", fontsize=11 if weight == "bold" else 10,
            fontweight=weight, color=_INK, linespacing=1.3,
        )  # fmt: skip
        drawn.set_in_layout(False)
        top = figure.transFigure.inverted().transform(drawn.get_window_extent())[0][1]
    # The layout makes room for one title of one weight only, so the panels are kept off these.
    figure.get_layout_engine().set(rect=(0, 0, 1, top - gap / height))
    figure.supxlabel(
        "\n".join(textwrap.fill(note, 92) for note in notes),
        x=0.01, ha="left", fontsize=9, color=_INK,
    )  # fmt: skip
    return figure


def _alt(text: str, stand_in: bool) -> str:
    return f"{_WARNING}. {text}" if stand_in else text


def _save(figure: Figure, path: Path) -> None:
    # No software version in the file, so that the same input gives the same bytes.
    figure.savefig(path, metadata={"Software": None})


def _plain_axes(axes) -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    axes.tick_params(labelsize=9, length=0)
    axes.grid(axis="x", color="#e4e3df", linewidth=0.8)
    axes.set_axisbelow(True)


def _target_label(axes, x: float, y: float, text: str, **place) -> None:
    """The name of a target line, on a white ground so that no line runs through it."""
    ground = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
    axes.text(x, y, text, fontsize=9, color=_INK, bbox=ground, zorder=4, **place)


def _n(results: Sequence[ExperimentResult]) -> int:
    return len(results[0].query_results)


def _unlabelled(results: Sequence[ExperimentResult]) -> list[str]:
    count = sum(r.outside_pool for r in results)
    if not count:
        return []
    return [f"{count} passages in first-5 places were never labelled and count as not relevant."]


def _listed(results: Sequence[ExperimentResult], name: str) -> str:
    return ", ".join(f"{r.experiment_id} {r.metrics[name]:.3f}" for r in results)


def _heatmap(source: _Source) -> tuple[Figure, str]:
    results, names = source.grid, list(METRICS)
    figure = _figure(
        2.0 + 0.42 * len(results),
        "Retrieval quality of each search setup in the grid",
        f"Means over {_n(results)} tuning-half questions",
        [
            (
                "Best first, by NDCG@5 and then MRR. A tick and bold type mark a value above the "
                "target, judged before rounding. Darker is higher, on a scale from 0 to 1."
            ),
            *_unlabelled(results),
        ],
        source,
        source.marked,
    )
    axes = figure.subplots()
    values = [[r.metrics[m] for m in names] for r in results]
    axes.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for y, row in enumerate(values):
        for x, (name, value) in enumerate(zip(names, row, strict=True)):
            met = value > TARGETS[name]
            axes.text(
                x, y, f"{value:.3f}" + (" ✓" if met else ""), ha="center", va="center",
                fontsize=10, fontweight="bold" if met else "normal",
                color="white" if value > 0.65 else _INK,
            )  # fmt: skip
    axes.set_xticks(range(len(names)), [f"{_NAMES[m]}\ntarget > {TARGETS[m]:.2f}" for m in names])
    axes.xaxis.tick_top()
    axes.set_yticks(range(len(results)), [_wrap(r.experiment_id, 30) for r in results])
    axes.tick_params(length=0, labelsize=9)
    for edge in range(1, len(results)):
        axes.axhline(edge - 0.5, color="white", linewidth=2)
    for edge in range(1, len(names)):
        axes.axvline(edge - 0.5, color="white", linewidth=2)
    alt = (
        f"Table coloured by value: four retrieval metrics for {len(results)} setups over "
        f"{_n(results)} tuning-half questions. NDCG@5, best first: {_listed(results, 'ndcg@5')}."
    )
    return figure, _alt(alt, source.marked)


def _dimension_groups(results: Sequence[ExperimentResult]) -> list[tuple[str, list]]:
    """For each value of each dimension, the setups that have it."""
    dimensions = (
        ("chunker", lambda s: s.chunker.kind, results),
        ("search", lambda s: {"bm25": "BM25"}.get(s.retriever.kind, s.retriever.kind), results),
        # BM25 uses no embedding model, so it says nothing about one.
        (
            "embedder",
            lambda s: s.embedder.model.split("/")[-1],
            [r for r in results if r.config.retriever.kind != "bm25"],
        ),
    )
    groups = []
    for dimension, value, among in dimensions:
        for each in sorted({value(r.config) for r in among}):
            groups.append((dimension, each, [r for r in among if value(r.config) == each]))
    return groups


def _dimensions(source: _Source) -> tuple[Figure, str]:
    results = source.grid
    groups = _dimension_groups(results)
    places, y = [], 0.0
    for n, (dimension, _, _) in enumerate(groups):
        y += 0.6 if n and dimension != groups[n - 1][0] else 0.0
        places.append(y)
        y += 1
    figure = _figure(
        9.6,
        "What each choice is worth: means over the setups that share it",
        f"Grid of {len(results)} setups, each a mean over {_n(results)} tuning-half questions",
        [
            (
                "The embedder rows leave out BM25, which uses no embedding model. Bars start at zero. "
                "A mean over setups is not the figure of any one setup."
            ),
            *_unlabelled(results),
        ],
        source,
        source.marked,
    )
    labels = [
        f"{dimension}: {_wrap(value, 20)}\n({len(among)} setups)"
        for dimension, value, among in groups
    ]
    said = []
    for axes, name in zip(figure.subplots(2, 2, sharey=True).flat, METRICS, strict=True):
        means = [sum(r.metrics[name] for r in among) / len(among) for _, _, among in groups]
        axes.barh(places, means, height=0.7, color=_BLUE)
        for place, mean in zip(places, means, strict=True):
            axes.text(1.04, place, f"{mean:.3f}", va="center", fontsize=9, color=_INK)
        target = TARGETS[name]
        axes.axvline(target, color=_INK, linestyle="--", linewidth=1)
        _target_label(axes, target, -0.75, f"target > {target:.2f}", ha="center", va="bottom")
        axes.set_title(_NAMES[name], fontsize=10, loc="left")
        axes.set_xlim(0, 1.22)
        axes.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
        axes.set_yticks(places, labels)
        axes.set_ylim(places[-1] + 0.6, -1.5)
        _plain_axes(axes)
        parts = ", ".join(f"{d} {v} {m:.3f}" for (d, v, _), m in zip(groups, means, strict=True))
        said.append(f"{_NAMES[name]} (target above {target:.2f}): {parts}.")
    alt = (
        f"Bar charts of mean metrics by chunker, kind of search and embedder, over {_n(results)} "
        f"tuning-half questions. {' '.join(said)}"
    )
    return figure, _alt(alt, source.marked)


def _limits(values: Sequence[float]) -> tuple[float, float]:
    low, high = min(values) - 0.04, max(values) + 0.04
    return max(0.0, math.floor(low * 10) / 10), min(1.04, math.ceil(high * 10) / 10)


# What the settings are called in a row label, which has little room.
_SHORT = {
    "retriever.kind": "search",
    "retriever.alpha": "alpha",
    "retriever.document_weight": "document weight",
    "reranker.model": "reranker",
    "reranker.pool": "pool",
}


def _short(change: str) -> str:
    for name, short in _SHORT.items():
        change = change.replace(name, short)
    return re.sub(r"[\w.-]+/", "", change)  # without a model's publisher


def _before_after(source: _Source) -> tuple[Figure, str]:
    decisions = source.logged_decisions
    count, number = len(decisions), _n(source.grid)
    figure = _figure(
        max(5.0, 3.0 + 0.95 * count),
        "Each change tried, before and after",
        f"{count} trials, each on the setup kept so far; means over {number} tuning-half questions",
        [
            (
                "Grey bar: before. Filled circle on a solid line: after a change that was KEPT. "
                "Hollow diamond on a dotted line: after a change that was dropped. The number above "
                "each is after minus before. A change is kept if NDCG@5 rises, or ties and MRR "
                "rises. Dashed line: the target."
            ),
            (
                "The axes do not start at zero. The first trial started from "
                f"{best(source.grid).experiment_id}."
            ),
        ],
        source,
        source.marked,
    )
    low, high = _limits(
        [v for d in decisions for v in (*d.before.values(), *d.after.values())]
        + list(TARGETS.values())
    )
    labels = [
        f"{n}. {'KEPT' if d.kept else 'dropped'}\n{_wrap(_short(d.change), 22)}"
        for n, d in enumerate(decisions, 1)
    ]
    for axes, name in zip(figure.subplots(1, 4, sharey=True), METRICS, strict=True):
        for y, d in enumerate(decisions):
            before, after = d.before[name], d.after[name]
            colour = _BLUE if d.kept else _ORANGE
            axes.plot(
                [before, after],
                [y, y],
                color=colour,
                linewidth=1.5,
                linestyle="-" if d.kept else ":",
            )
            axes.plot(before, y, marker="|", markersize=14, markeredgewidth=2.5, color=_GREY)
            axes.plot(
                after,
                y,
                marker="o" if d.kept else "D",
                markersize=7,
                color=colour,
                markerfacecolor=colour if d.kept else "none",
                markeredgewidth=1.6,
                linestyle="none",
                gid="kept" if d.kept else "dropped",
            )
            _target_label(
                axes,
                0.5,
                y - 0.3,
                f"{d.delta[name]:+.3f}",
                transform=axes.get_yaxis_transform(),
                ha="center",
                va="center",
                fontweight="bold" if d.kept else "normal",
            )
        target = TARGETS[name]
        axes.axvline(target, color=_INK, linestyle="--", linewidth=1)
        axes.set_title(f"{_NAMES[name]}\ntarget > {target:.2f}", fontsize=10)
        axes.set_xlim(low, high)
        axes.set_yticks(range(count), labels)
        axes.set_ylim(count - 0.5, -0.6)
        axes.locator_params(axis="x", nbins=3)
        _plain_axes(axes)
    steps = " ".join(
        f"Trial {n}, {d.change}: {'kept' if d.kept else 'dropped'}; "
        + ", ".join(
            f"{_NAMES[m]} {d.before[m]:.3f} to {d.after[m]:.3f} ({d.delta[m]:+.3f})"
            for m in METRICS
        )
        + "."
        for n, d in enumerate(decisions, 1)
    )
    alt = f"Before and after for {count} trials over {number} tuning-half questions. {steps}"
    return figure, _alt(alt, source.marked)


def _radar(source: _Source) -> tuple[Figure, str]:
    file = source.scores
    made = file.averages
    stand_in = source.marked or file.judge == STAND_IN_JUDGE
    figure = _figure(
        4.8,
        "Answer scores from 1 to 5 for the setup that the trials end with",
        f"{file.setup}\nMeans over the answers to {made.answers} tuning-half questions",
        [
            (
                f"Scored by {file.judge}. The score file does not say whether that judge agrees with "
                "the author's blind scores. An answer that failed, or that declined a question the "
                "book answers, scores 1 on everything."
            ),
            "The centre of the radar is 0.",
        ],
        source,
        stand_in,
    )
    grid = figure.add_gridspec(1, 2, width_ratios=[1.35, 1])
    radar, table = figure.add_subplot(grid[0], projection="polar"), figure.add_subplot(grid[1])
    means = [made.means[c] for c in CRITERIA]
    angles = [2 * math.pi * n / len(CRITERIA) for n in range(len(CRITERIA))]
    closed = [*angles, angles[0]]
    radar.plot(closed, [*means, means[0]], color=_BLUE, linewidth=2, marker="o", clip_on=False)
    radar.fill(closed, [*means, means[0]], color=_BLUE, alpha=0.15)
    ring = [2 * math.pi * n / 200 for n in range(201)]
    radar.plot(ring, [TARGET] * len(ring), color=_INK, linestyle="--", linewidth=1)
    # Outside the circle, where no line can run through the words.
    radar.annotate(
        f"dashed ring\ntarget: above {TARGET}",
        (7 * math.pi / 4, TARGET),
        (0.93, 0.02),
        textcoords="axes fraction",
        fontsize=9,
        color=_INK,
        arrowprops={"arrowstyle": "-", "color": _INK, "linewidth": 0.8},
    )
    names = [c.replace("_", "\n").capitalize() for c in CRITERIA]
    radar.set_xticks(angles, names)
    radar.set_ylim(0, 5)
    radar.set_yticks([1, 2, 3, 4, 5], [])
    ground = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    for level in range(1, 6):  # over the lines, which could run through a number
        radar.text(
            5 * math.pi / 4, level, str(level), ha="center", va="center", fontsize=9,
            color=_INK, bbox=ground, zorder=5,
        )  # fmt: skip
    radar.tick_params(labelsize=9)
    # Each name starts at the ring and runs away from it.
    radar.tick_params(axis="x", pad=2)
    sides = (("left", "center"), ("center", "bottom"), ("right", "center"), ("center", "top"))
    for label, (across, up) in zip(radar.get_xticklabels(), sides, strict=True):
        label.set(ha=across, va=up)
    table.axis("off")
    rows = [(c.replace("_", " ").capitalize(), c) for c in CRITERIA] + [("All four", OVERALL)]
    for n, (label, key) in enumerate(rows):
        y = 0.86 - 0.17 * n
        verdict = f"above {TARGET}" if made.above_target[key] else f"NOT above {TARGET}"
        weight = "bold" if key == OVERALL else "normal"
        table.text(0, y, label, fontsize=10, fontweight=weight, color=_INK)
        table.text(1, y, f"{made.means[key]:.2f}", fontsize=12, ha="right", color=_INK)
        table.text(1, y - 0.065, verdict, fontsize=9, ha="right", color=_INK)
    said = ", ".join(f"{label.lower()} {made.means[key]:.2f}" for label, key in rows)
    alt = (
        f"Radar chart of the judge's mean scores for {file.setup} over {made.answers} "
        f"tuning-half questions, against a target above {TARGET}: {said}."
    )
    return figure, _alt(alt, stand_in)


def _latency(source: _Source) -> tuple[Figure, str]:
    results, measured = source.grid, source.measurement
    stand_in = source.marked or measured.stand_in
    number = _n(results)
    machines = {
        tuple(sorted((k, v) for k, v in m.items() if k != "device"))
        for m in (*(r.machine for r in results), measured.machine)
    }
    notes = [
        (
            "Top: the time of one search, for every setup of the grid. Bottom: the time of one "
            "question from start to answer, for the setup that the trials end with. The target is for the bottom only."
        ),
        (
            f"{measured.failed} of the {measured.questions} measured questions got no answer; their "
            "time is counted."
            if measured.failed
            else f"All {measured.questions} measured questions got an answer."
        ),
    ]
    if len(machines) > 1:
        notes.append("The times were taken on different machines, so they do not compare.")
    figure = _figure(
        4.8 + 0.3 * len(results),
        "Time taken: search by setup, and a whole question for the final one",
        f"{number} tuning-half questions for search, {measured.questions} tuning-half questions "
        "for whole answers",
        notes,
        source,
        stand_in,
    )
    top, bottom = figure.subplots(2, 1, height_ratios=[len(results), 5])
    ordered = sorted(results, key=lambda r: (r.latency_ms["median"], r.experiment_id))
    limit = max(r.latency_ms["p95"] for r in ordered) or 1.0
    for y, r in enumerate(ordered):
        median, p95 = r.latency_ms["median"], r.latency_ms["p95"]
        top.plot([median, p95], [y, y], color=_GREY, linewidth=1.5)
        top.plot(median, y, marker="o", color=_BLUE, markersize=7, clip_on=False, zorder=3)
        top.plot(p95, y, marker="|", color=_INK, markersize=11, markeredgewidth=2)
        top.text(
            1.03, y, f"{median:.1f} / {p95:.1f}", transform=top.get_yaxis_transform(),
            va="center", fontsize=9, color=_INK,
        )  # fmt: skip
    top.set_yticks(range(len(ordered)), [_wrap(r.experiment_id, 42) for r in ordered])
    top.set_ylim(len(ordered) - 0.4, -0.6)
    top.set_xlim(0, limit * 1.05)
    top.set_title(
        "Search, ms: median (circle) and 95th percentile (bar),\nprinted as median / p95",
        fontsize=10, loc="left",
    )  # fmt: skip
    _plain_axes(top)

    parts = {"retrieval": "search", "answer": "answer", "total": "whole question"}
    spreads = [measured.seconds_per_question[p] for p in parts]
    for y, s in enumerate(spreads):
        bottom.barh(y, s.mean, height=0.6, color=_BLUE)
        bottom.plot(
            s.median, y, marker="o", color="white", markeredgecolor=_INK, markersize=6,
            clip_on=False, zorder=3,
        )  # fmt: skip
        bottom.plot(s.worst, y, marker="|", color=_INK, markersize=16, markeredgewidth=2)
        bottom.text(
            1.03, y, f"{s.mean:.2f} / {s.median:.2f} / {s.worst:.2f}",
            transform=bottom.get_yaxis_transform(), va="center", fontsize=9, color=_INK,
        )  # fmt: skip
    bottom.axvline(TARGET_S, color=_INK, linestyle="--", linewidth=1)
    name = f"target: at most {TARGET_S:g} s"
    _target_label(bottom, TARGET_S, -0.6, name, ha="center", va="bottom")
    bottom.set_yticks(range(len(parts)), list(parts.values()))
    bottom.set_ylim(2.6, -1.2)
    bottom.set_xlim(0, max(TARGET_S * 1.25, max(s.worst for s in spreads) * 1.05))
    bottom.set_title(
        f"{_wrap(measured.setup, 48)}\nSeconds: mean (bar), median (circle), worst (line),\n"
        "printed as mean / median / worst",
        fontsize=10, loc="left",
    )  # fmt: skip
    _plain_axes(bottom)

    searched = ", ".join(
        f"{r.experiment_id} {r.latency_ms['median']:.1f}/{r.latency_ms['p95']:.1f}" for r in ordered
    )
    whole = ", ".join(
        f"{label} {s.mean:.2f}/{s.median:.2f}/{s.worst:.2f}"
        for label, s in zip(parts.values(), spreads, strict=True)
    )
    alt = (
        f"Times over {number} tuning-half questions. Search median/p95 in ms: {searched}. Seconds "
        f"for {measured.setup} as mean/median/worst, over {measured.questions} questions: {whole}; "
        f"target at most {TARGET_S:g} s."
    )
    return figure, _alt(alt, stand_in)


def _sweep(source: _Source) -> tuple[Figure, str]:
    results = source.sweep
    alphas = [r.config.retriever.alpha for r in results]
    base = results[0].config
    figure = _figure(
        6.0,
        "Hybrid search: the weight between meaning and exact words",
        f"{base.chunker.kind} chunks, {base.embedder.model.split('/')[-1]}; means over "
        f"{_n(results)} tuning-half questions",
        [
            (
                "alpha is the weight of the dense (meaning) score, and 1 - alpha that of BM25 (exact "
                "words). Only these weights were run; the lines between them are not measurements. "
                "The axes do not start at zero."
            ),
            *_unlabelled(results),
        ],
        source,
        source.marked,
    )
    low, high = _limits([r.metrics[m] for r in results for m in METRICS] + list(TARGETS.values()))
    span = max(alphas) - min(alphas)
    said = []
    for axes, name in zip(figure.subplots(2, 2).flat, METRICS, strict=True):
        values = [r.metrics[name] for r in results]
        target = TARGETS[name]
        axes.plot(alphas, values, color=_BLUE, linewidth=2, marker="o", markersize=7)
        for alpha, value in zip(alphas, values, strict=True):
            axes.annotate(
                f"{value:.3f}", (alpha, value), (0, 7), textcoords="offset points",
                ha="center", fontsize=9, color=_INK,
            )  # fmt: skip
        axes.axhline(target, color=_INK, linestyle="--", linewidth=1)
        right = max(alphas) + 0.7 * span
        _target_label(axes, right, target, f"target > {target:.2f}", ha="right", va="bottom")
        axes.set_title(_NAMES[name], fontsize=10, loc="left")
        axes.set_xlim(min(alphas) - 0.15 * span, right)
        axes.set_ylim(low, high + 0.04)
        axes.set_xticks(alphas, [f"{a:g}" for a in alphas])
        axes.set_xlabel("alpha", fontsize=9)
        _plain_axes(axes)
        axes.grid(axis="y", color="#e4e3df", linewidth=0.8)
        parts = ", ".join(f"{a:g}: {v:.3f}" for a, v in zip(alphas, values, strict=True))
        said.append(f"{_NAMES[name]} (target above {target:.2f}) {parts}.")
    alt = (
        f"Line charts of each metric against the hybrid weight alpha, over {_n(results)} "
        f"tuning-half questions. {' '.join(said)}"
    )
    return figure, _alt(alt, source.marked)


_CHARTS = {
    "01_metrics_heatmap": _heatmap,
    "02_dimension_impact": _dimensions,
    "03_before_after": _before_after,
    "04_answer_radar": _radar,
    "05_latency": _latency,
    "06_alpha_sweep": _sweep,
}


def _edition(notice: Path | None) -> str:
    path = Path(notice) if notice else next((p for p in NOTICES if p.is_file()), NOTICES[0])
    text = _read(path, str(path), lambda p: p.read_text(encoding="utf-8"))
    if found := re.search(r"version (v\d+(?:\.\d+)*)", text):
        return found[1]
    raise ValueError(f"{path} does not name the book's version")


def make_all(
    results_dir: Path,
    out_dir: Path,
    *,
    run: str | None = None,
    setup: str | None = None,
    grid: Path = GRID,
    trials: Path = TRIALS,
    log: Path | None = None,
    notice: Path | None = None,
) -> list[Path]:
    """Draw the six charts into `out_dir`, with their alt text in charts.md, and list them.

    `run` names the folder under `results_dir` that everything is read from, and is needed only if
    there is more than one. The answer scores and the times of whole questions are those of the
    setup that the trials end with; `setup` only makes sure which one that is. `log` is the
    iteration log, if not the kept one. A chart that cannot be drawn raises ChartsRefused, after
    the others are drawn.
    """
    edition = _edition(notice)
    source = _Source(results_dir, run, setup, grid, trials, log, edition)
    with suppress(_Unreadable):  # a grid file that does not load is refused chart by chart
        _ = source.folder  # an unclear run stops here, before an earlier chart is removed
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    made, refused, alts = [], {}, ["# Charts", "", f"Book edition {edition}.", ""]
    with style.context("default"):  # not as the computer's own settings have it
        for name, draw in _CHARTS.items():
            path = out / f"{name}.png"
            try:
                figure, alt = draw(source)
            except ValueError as error:
                refused[name] = str(error)
                path.unlink(missing_ok=True)  # an earlier chart would pass for one of these files
                alts += [f"## {path.name}", "", f"Not drawn: {error}", ""]
                continue
            _save(figure, path)
            made.append(path)
            alts += [f"## {path.name}", "", alt, ""]
    save_text(out / "charts.md", "\n".join(alts).rstrip() + "\n")
    if refused:
        raise ChartsRefused(refused, made)
    return made
