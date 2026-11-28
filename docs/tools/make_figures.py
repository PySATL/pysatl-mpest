#!/usr/bin/env python3
"""Build the figures of ``README.md`` and of the user guide that are not produced by the notebooks.

Every figure is computed from the library, so it follows the code: run the script again after a change that
affects the examples and commit the PNGs together with the change. The sample and the calls repeat the examples
of ``tests/e2e/initializers/test_task_examples.py`` and of the notebook ``local-optima.ipynb``; the seeds are
fixed, so the output is reproducible.

Usage::

    poetry run python docs/tools/make_figures.py [--only NAME ...] [--out DIR]

The PNGs are written to ``docs/source/user_guide/figures/`` by default, at most 900 px wide.
"""

import argparse
import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from pysatl_core.families import ParametricFamilyRegister
from pysatl_core.types import FamilyName
from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import StepBreakpointer
from pysatl_mpest.initializers import (
    ClusterInitializer,
    InitializationError,
    Initializer,
    KMeansPartitioner,
    MultiStartInitializer,
    QuantilePartitioner,
    RandomCentersPartitioner,
    RefiningInitializer,
)
from pysatl_mpest.optimizers import ScipyNelderMead

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "source" / "user_guide" / "figures"
DPI = 100
WIDTH = 9.0
SEED = 42
N_INIT = 10
GRID = np.linspace(-13, 14, 600)


def example_sample() -> np.ndarray:
    """Two normal components and one exponential component, as ``tests.helpers.scenarios.example_sample``."""

    rng = np.random.default_rng(SEED)
    return np.concatenate([rng.normal(-8, 1, 200), rng.normal(-3, 0.7, 200), rng.exponential(2, 300)])


def families() -> list:
    """``[normal, normal, expon]`` of the example."""

    normal = ParametricFamilyRegister.get(FamilyName.NORMAL)
    expon = ParametricFamilyRegister.get(FamilyName.EXPONENTIAL)
    return [normal, normal, expon]


def six_modes() -> tuple[np.ndarray, list]:
    """Six normal modes at uneven distances and their families, as in the notebook ``local-optima.ipynb``."""

    normal = ParametricFamilyRegister.get(FamilyName.NORMAL)
    truth = MixtureModel([normal(mu=m, sigma=1) for m in [-20, -14, -4, 0, 9, 20]])
    return truth.generate(size=900, random_state=3), [normal] * 6


def em(steps: int) -> EM:
    """EM with a fixed number of iterations, as in the examples."""

    return EM(breakpointers=[StepBreakpointer(steps)], pruners=[], optimizer=ScipyNelderMead())


def histogram(ax: Axes, X: np.ndarray) -> None:
    """Density histogram of the sample in light grey."""

    ax.hist(X, bins=70, density=True, color="#d9d9d9", edgecolor="#bfbfbf", linewidth=0.5, label="sample")


def density(ax: Axes, mixture: MixtureModel, **style: object) -> None:
    """Density of a mixture on the common grid."""

    ax.plot(GRID, mixture.pdf(GRID), **style)


def components(ax: Axes, mixture: MixtureModel) -> None:
    """Weighted densities of the components: dotted for ``Normal``, dash-dotted for the others."""

    for weight, component in zip(mixture.weights, mixture):
        style = ":" if component.family_name == "Normal" else "-."
        ax.plot(GRID, weight * MixtureModel([component]).pdf(GRID), color="#555555", linewidth=1.0, linestyle=style)


def finish(ax: Axes, title: str) -> None:
    """Common look of a density panel."""

    ax.set_title(title, fontsize=11)
    ax.set_xlim(GRID[0], GRID[-1])
    ax.set_xlabel("x")
    ax.spines[["top", "right"]].set_visible(False)


def readme_start(out: Path) -> Path:
    """The README example: EM from the start chosen by a multistart over a short EM."""

    X = example_sample()
    initializer = ClusterInitializer(KMeansPartitioner())
    refined = RefiningInitializer(initializer, em(20))
    start = MultiStartInitializer(refined, n_init=N_INIT).initialize(X, families(), random_state=SEED)
    result = em(100).fit(X, start)

    fig, ax = plt.subplots(figsize=(WIDTH, 3.4), dpi=DPI)
    histogram(ax, X)
    components(ax, result)
    density(ax, result, color="black", linewidth=1.8, label="fitted mixture")
    finish(ax, "[normal, normal, expon]: EM from the start chosen by MultiStartInitializer")
    ax.legend(frameon=False, fontsize=9)
    return save(fig, out / "readme-start.png")


def partitioner_starts(out: Path) -> Path:
    """Starts of ``ClusterInitializer`` with k-means and with quantile segments on the same sample."""

    X = example_sample()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.2), dpi=DPI, sharey=True)
    for ax, (name, partitioner) in zip(
        axes, [("KMeansPartitioner", KMeansPartitioner()), ("QuantilePartitioner", QuantilePartitioner())]
    ):
        start = ClusterInitializer(partitioner).initialize(X, families(), random_state=SEED)
        histogram(ax, X)
        components(ax, start)
        density(ax, start, color="black", linewidth=1.6)
        finish(ax, f"{name}: log-likelihood {start.loglikelihood(X):.0f}")
    fig.tight_layout()
    return save(fig, out / "partitioner-starts.png")


def run_scores(initializer: Initializer, X: np.ndarray, families: list) -> list[float]:
    """Log-likelihood of every run of a multistart with seed 0; ``nan`` for a failed run.

    Run ``i`` of ``MultiStartInitializer`` gets child ``i`` of ``default_rng(seed).spawn(n_init)``.
    """

    scores = []
    for child in np.random.default_rng(0).spawn(N_INIT):
        try:
            scores.append(initializer.initialize(X, families, random_state=child).loglikelihood(X))
        except InitializationError:
            scores.append(np.nan)
    return scores


def multistart_runs(out: Path) -> Path:
    """Log-likelihood of the runs of a multistart: by the start and by the result of a short EM."""

    X, modes = six_modes()
    initializer = ClusterInitializer(RandomCentersPartitioner())
    refined = RefiningInitializer(initializer, em(20))
    runs = np.arange(1, N_INIT + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        series = [
            ("start of ClusterInitializer", run_scores(initializer, X, modes), "o", "white", -16),
            ("after 20 EM iterations (RefiningInitializer)", run_scores(refined, X, modes), "s", "black", 8),
        ]

    fig, ax = plt.subplots(figsize=(WIDTH, 3.6), dpi=DPI)
    for label, scores, marker, face, offset in series:
        ax.plot(runs, scores, color="black", linewidth=0.8, marker=marker, markerfacecolor=face, label=label)
        best = int(np.nanargmax(scores))
        ax.annotate(
            "best", (runs[best], scores[best]), textcoords="offset points", xytext=(0, offset), ha="center", fontsize=9
        )
    ax.set_xticks(runs)
    ax.margins(y=0.15)
    ax.set_xlabel("run")
    ax.set_ylabel("log-likelihood on X")
    ax.set_title(f"Six normal modes, MultiStartInitializer(n_init={N_INIT}): runs and the best one", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    return save(fig, out / "multistart-runs.png")


def save(fig: plt.Figure, path: Path) -> Path:
    """Write a figure and close it."""

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


FIGURES: dict[str, Callable[[Path], Path]] = {
    "readme-start": readme_start,
    "partitioner-starts": partitioner_starts,
    "multistart-runs": multistart_runs,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=sorted(FIGURES), help="build only these figures")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or FIGURES:
        print(f"{name} -> {FIGURES[name](args.out)}")


if __name__ == "__main__":
    main()
