<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/PySATL/pysatl-mpest/main/docs/source/_static/logo-stacked-dark.svg">
    <img alt="pysatl-mpest" src="https://raw.githubusercontent.com/PySATL/pysatl-mpest/main/docs/source/_static/logo-stacked-light.svg" width="340">
  </picture>
</p>

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![CI](https://github.com/PySATL/pysatl-mpest/actions/workflows/check.yml/badge.svg)
<a href="https://github.com/PySATL/pysatl-mpest/blob/main/LICENSE"><img alt="License: MIT" src="https://black.readthedocs.io/en/stable/_static/license.svg"></a>

## Installation

The package is developed with [Poetry](https://python-poetry.org/). Clone the repository and install the dependencies:

```
poetry install
```

## Abstract

This package implements EM-type algorithms for estimating the parameters of a finite mixture of distributions:

$$f(x \mid \Psi) = \sum_{j=1}^k \omega_j f_j(x \mid \theta_j)$$

- $f(x \mid \Psi)$ - the mixture density
- $k$ - the number of components
- $f_j(x \mid \theta_j)$ - the density of the $j$-th component
- $\omega_j$ - the weight (prior probability) of the $j$-th component
- $\theta_j$ - the parameters of the $j$-th component
- $\Psi = (\omega_1, \dots, \omega_k, \theta_1, \dots, \theta_k)$ - all parameters of the mixture

The problem is to estimate $\Psi$ from a sample when $k$ and the families of the components are known (or guessed). The initial approximation is either given by the user or built from the sample by the `initializers` module.

The components of a mixture are distributions of [pysatl-core](https://github.com/PySATL/pysatl-core), so the package works with any family registered there, and a mixture may consist of different families, for example Gaussian and exponential ones. The package itself is concerned with the estimation algorithms and the optimizers they use.

## Usage

A component is created from a family that is registered in `pysatl-core`: `normal(mu=0.0, sigma=1.0)` is a normal distribution, and `normal.view(mu=0.0)(sigma=1.0)` is one whose mean is fixed and is not estimated. A `MixtureModel` holds the components and their weights. Importing `pysatl_mpest` registers the built-in families of `pysatl-core`.

The estimators fit a `MixtureModel` to a sample starting from an initial approximation:

- `EM` fits the mixture by the classic Expectation-Maximization algorithm: the E-step computes the responsibilities of the observations and the M-step updates the weights and every free parameter of each component by maximizing the Q-function.
- `CEM` is the classification variant of `EM`: the E-step assigns every observation entirely to its most likely component. It converges in a few iterations, but its estimates are biased when the components overlap, so it is mostly used as a short run that chooses a start for `EM`.
- `ECM` replaces the joint M-step of a component with conditional steps: the Q-function is maximized over ordered groups of the component's parameters, given by `parameter_groups` in `fit`, for example `parameter_groups={0: [{"sigma"}, {"mu"}]}`. Without `parameter_groups`, `ECM` is identical to `EM`.
- `ECME` chooses for every component whether to maximize the Q-function or the observed data likelihood directly. By default (`default_strategy="odl"`) every component maximizes the observed data likelihood; `q_indices_raw` and `odl_indices_raw` in `fit` choose the strategy per component.

All of them take the same arguments:

- `breakpointers` - the stopping criteria. `StepBreakpointer(max_steps)` stops after a number of iterations, `LikelihoodBreakpointer(threshold)` stops when the log-likelihood no longer changes by more than the threshold.
- `pruners` - strategies that remove components during the fit. `PriorThresholdPruner(threshold)` removes the components whose weight falls below the threshold. May be empty.
- `optimizer` - a numerical optimizer for the parameters that have no closed-form estimate: `ScipyNelderMead` or `ScipyPowell`. For the normal (`meanStd`) and exponential (`rate`) parametrizations the estimates are computed analytically.

See the [estimator guide](docs/source/user_guide/estimators.md) for how to choose and configure an estimator.

### Code example

```Python
from pysatl_core.families import ParametricFamilyRegister
from pysatl_core.types import FamilyName

from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import LikelihoodBreakpointer, PriorThresholdPruner, StepBreakpointer
from pysatl_mpest.optimizers import ScipyNelderMead

normal = ParametricFamilyRegister.get(FamilyName.NORMAL)


def show(mixture: MixtureModel) -> None:
    for weight, component in zip(mixture.weights, mixture):
        parameters = {name: round(value, 3) for name, value in component.parameters.items()}
        print(f"weight={weight:.3f}  {parameters}")


# A sample from a mixture of two normal distributions.
truth = MixtureModel([normal(mu=0.0, sigma=1.0), normal(mu=6.0, sigma=1.5)], weights=[0.4, 0.6])
X = truth.generate(size=2000, random_state=0)

# The initial approximation: the number and the families of the components are known, the parameters are guessed.
start = MixtureModel([normal(mu=1.0, sigma=2.0), normal(mu=4.0, sigma=2.0)], weights=[0.5, 0.5])

em = EM(
    breakpointers=[LikelihoodBreakpointer(1e-6), StepBreakpointer(200)],
    pruners=[PriorThresholdPruner(0.05)],
    optimizer=ScipyNelderMead(),
)
show(em.fit(X, start))

# The mean of the first component is known: fix it, and only its standard deviation is estimated.
start = MixtureModel([normal.view(mu=0.0)(sigma=2.0), normal(mu=4.0, sigma=2.0)], weights=[0.5, 0.5])
show(em.fit(X, start))
```

Output:

```
weight=0.405  {'mu': -0.052, 'sigma': 0.972}
weight=0.595  {'mu': 5.978, 'sigma': 1.495}
weight=0.406  {'sigma': 0.98}
weight=0.594  {'mu': 5.984, 'sigma': 1.489}
```

`parameters` of a component lists only its free parameters, so the fixed mean of the first component is not shown in the second fit; it stays exactly `0.0`.

### Initial approximation

When only the families of the components are known, `initializers` builds the starting mixture from the sample. `ClusterInitializer` partitions the sample into clusters, assigns a cluster to every family and estimates each component from its cluster; `MultiStartInitializer` repeats it and keeps the best start, and `RefiningInitializer` compares the starts after a short EM run. The components of the start follow the order of `families`.

```Python
import numpy as np
from pysatl_core.families import ParametricFamilyRegister
from pysatl_core.types import FamilyName

from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import StepBreakpointer
from pysatl_mpest.initializers import ClusterInitializer, KMeansPartitioner, MultiStartInitializer, RefiningInitializer
from pysatl_mpest.optimizers import ScipyNelderMead

normal = ParametricFamilyRegister.get(FamilyName.NORMAL)
expon = ParametricFamilyRegister.get(FamilyName.EXPONENTIAL)


def show(mixture: MixtureModel) -> None:
    for weight, component in zip(mixture.weights, mixture):
        parameters = {name: round(value, 3) for name, value in component.parameters.items()}
        print(f"weight={weight:.3f}  {component.family_name} {parameters}")


# Two normal modes and an exponential one; only the families of the components are known.
rng = np.random.default_rng(42)
X = np.concatenate([rng.normal(-8, 1, 200), rng.normal(-3, 0.7, 200), rng.exponential(2, 300)])
families = [normal, normal, expon]

# The best of 10 k-means starts, each refined by 20 EM iterations.
short_em = EM(breakpointers=[StepBreakpointer(20)], pruners=[], optimizer=ScipyNelderMead())
initializer = RefiningInitializer(ClusterInitializer(KMeansPartitioner()), short_em)
start = MultiStartInitializer(initializer, n_init=10).initialize(X, families, random_state=42)

em = EM(breakpointers=[StepBreakpointer(100)], pruners=[], optimizer=ScipyNelderMead())
show(em.fit(X, start))
```

Output:

```
weight=0.284  Normal {'mu': -8.043, 'sigma': 0.86}
weight=0.287  Normal {'mu': -2.995, 'sigma': 0.724}
weight=0.429  Exponential {'lambda_': 0.459}
```

![The sample and the mixture fitted from the start built by MultiStartInitializer](https://raw.githubusercontent.com/PySATL/pysatl-mpest/main/docs/source/user_guide/figures/readme-start.png)

See the [initial approximation guide](docs/source/user_guide/initializers.md) for the partitioning methods, the multistart, fixed parameters and failed runs.

### Structure selection

When the number of the components or their families are unknown too, `structure_selection` chooses them from the sample. `CriterionStructureSelector` fits every combination of the given families and compares the fits by an information criterion. `KDEPeaksCountSelector` and `BootstrapLRTCountSelector` choose only the number of components: by the peaks of a kernel density estimate and by a sequential likelihood ratio test.

The code below continues the previous example: it uses the same `X`, `initializer`, families and `show`.

```Python
from pysatl_mpest.information_criteria import BIC
from pysatl_mpest.structure_selection import CriterionStructureSelector

selector = CriterionStructureSelector(BIC(), {normal, expon}, max_components=3, initializer=initializer)
result = selector.select(X, random_state=42)

print(result.k, [str(family.name) for family in result.families])
show(result.mixture)
```

Output:

```
3 ['Exponential', 'Normal', 'Normal']
weight=0.429  Exponential {'lambda_': 0.459}
weight=0.284  Normal {'mu': -8.043, 'sigma': 0.86}
weight=0.287  Normal {'mu': -2.995, 'sigma': 0.724}
```

See the chapter [`05-structure-selection-api.ipynb`](notebooks/user_guide/05-structure-selection-api.ipynb) for the selectors, the criteria and how to choose between them.

## Requirements
- python >= 3.12, < 3.14
- numpy
- scipy
- pysatl-core
- scikit-learn (optional, only for `SklearnPartitioner`): `pip install pysatl-mpest[sklearn]`
