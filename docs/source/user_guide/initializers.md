# Начальное приближение
**Назначение:** показать, как построить начальную смесь по выборке, когда известны число компонент и их семейства, но не параметры.

Оценщики `EM`, `CEM`, `ECM` и `ECME` улучшают смесь от итерации к итерации, поэтому им нужна начальная смесь. В [быстром старте](quickstart.md) её параметры угадывались по гистограмме. Модуль `initializers` строит её сам: по выборке `X` и списку семейств `families`, по одному на компоненту.

## Пример

Выборка из трёх мод: две нормальные и одна экспоненциальная, 700 наблюдений.

```python
import numpy as np
from pysatl_core.families import ParametricFamilyRegister
from pysatl_core.types import FamilyName

from pysatl_mpest.core import MixtureModel
from pysatl_mpest.estimators import EM
from pysatl_mpest.estimators.iterative import StepBreakpointer
from pysatl_mpest.initializers import ClusterInitializer, KMeansPartitioner
from pysatl_mpest.optimizers import ScipyNelderMead

normal = ParametricFamilyRegister.get(FamilyName.NORMAL)
expon = ParametricFamilyRegister.get(FamilyName.EXPONENTIAL)


def show(mixture: MixtureModel) -> None:
    for weight, component in zip(mixture.weights, mixture):
        parameters = {name: round(value, 3) for name, value in component.parameters.items()}
        print(f"weight={weight:.3f}  {component.family_name} {parameters}")


rng = np.random.default_rng(42)
X = np.concatenate([rng.normal(-8, 1, 200), rng.normal(-3, 0.7, 200), rng.exponential(2, 300)])

initializer = ClusterInitializer(KMeansPartitioner())
start = initializer.initialize(X, [normal, normal, expon], random_state=42)
show(start)

em = EM(breakpointers=[StepBreakpointer(100)], pruners=[], optimizer=ScipyNelderMead())
show(em.fit(X, start))
```

Вывод:

```text
weight=0.284  Normal {'mu': -8.045, 'sigma': 0.857}
weight=0.287  Normal {'mu': -2.996, 'sigma': 0.725}
weight=0.429  Exponential {'lambda_': 0.459}
weight=0.284  Normal {'mu': -8.043, 'sigma': 0.86}
weight=0.287  Normal {'mu': -2.995, 'sigma': 0.724}
weight=0.429  Exponential {'lambda_': 0.459}
```

`ClusterInitializer` разбил выборку на три кластера k-means, для каждого семейства выбрал кластер и оценил по нему параметры компоненты. Моды здесь хорошо разделены, поэтому старт уже близок к итогу `EM`.

Точки кластера вне носителя семейства (например, отрицательные для `Exponential`) в оценку компоненты не идут, но такая пара не покрывает кластер и в назначение обычно не попадает. Если без таких пар назначения нет, инициализатор повторяет сопоставление, считая правдоподобие пар только по точкам в носителе (это эвристика); не помогло и это — `initialize` бросает `InitializationError`, причины которой перечислены в разделе «Если запуск не удался».

- **Порядок компонент совпадает с `families`:** компонента 2 — экспоненциальная. Одинаковые семейства упорядочены по среднему кластера: компонента 0 — левая из двух нормальных мод в любом запуске. На номера компонент опираются настройки `ECM` и `ECME`.
- **Результат воспроизводим:** с целым `random_state` одинаковые аргументы дают одинаковую смесь. С `np.random.Generator` вызовы продолжают его поток, с `None` — берут свежую случайность.
- **Старт проверен:** в нём столько компонент, сколько семейств, и он покрывает всю выборку, так что `fit` с него стартует.

## Способ разбиения

Сильнее всего на старт влияет способ разбиения, поэтому `ClusterInitializer` требует его явно:

| Способ | Что делает | Когда брать |
| --- | --- | --- |
| `KMeansPartitioner()` | Один запуск k-means++ | По умолчанию |
| `QuantilePartitioner()` | Отрезки отсортированной выборки с равным числом точек, без случайности | Нужен воспроизводимый старт без сида |
| `RandomCentersPartitioner()` | Случайные центры из выборки, точка — к ближайшему | Дешёвый источник разных стартов для мультистарта |
| `SklearnPartitioner(clusterer)` | Кластеризатор scikit-learn с параметром `n_clusters` | Агломеративное или спектральное разбиение, очень большие выборки |

`SklearnPartitioner` требует scikit-learn: `pip install pysatl-mpest[sklearn]`. Агломеративное и спектральное разбиение квадратичны по числу точек и годятся примерно до $10^4$ наблюдений.

```{figure} figures/partitioner-starts.png
:alt: Два графика: гистограмма выборки и стартовые смеси k-means и отрезков квантилей

Старты на выборке примера. Отрезки квантилей делят выборку на три равные части, примерно по 233 точки, а моды здесь из 200, 200 и 300 точек, поэтому границы проходят не между модами и старт хуже.
```

## Мультистарт

Один запуск со случайным разбиением может дать плохой старт, из которого `EM` попадёт в локальный максимум. `MultiStartInitializer` повторяет любой инициализатор `n_init` раз и возвращает смесь с наибольшим логарифмом правдоподобия:

```python
from pysatl_mpest.initializers import MultiStartInitializer, MultiStartRefiningInitializer

# Лучший из 10 запусков по правдоподобию старта.
start = MultiStartInitializer(initializer, n_init=10).initialize(X, [normal, normal, expon], random_state=42)

# Лучший из 10 запусков по итогу 20 итераций EM (схема emEM).
short_em = EM(breakpointers=[StepBreakpointer(20)], pruners=[], optimizer=ScipyNelderMead())
emem = MultiStartRefiningInitializer(initializer, short_em, n_init=10)
start = emem.initialize(X, [normal, normal, expon], random_state=42)

show(em.fit(X, start))
```

На выборке примера все запуски сходятся к одной смеси, и вывод совпадает с выводом `EM` выше. Разница видна на выборках с многими модами:

```{figure} figures/multistart-runs.png
:alt: Логарифм правдоподобия десяти запусков мультистарта: по старту и после 20 итераций EM

Шесть нормальных мод, десять запусков со случайными центрами. Лучший по старту запуск 6 после 20 итераций `EM` уступает запуску 8.
```

- **По старту** сравнивать дёшево, но лучший старт не обязательно приводит к лучшему итогу.
- **По итогу короткого `EM`** (`MultiStartRefiningInitializer`) плохие запуски успевают проявиться, а лучший затем доводится полным `EM`. Это стоит `n_init` вызовов `fit`. Длину короткого прогона задают breakpointers оценщика. Обратное вложение `RefiningInitializer(MultiStartInitializer(...), short_em)` уточняет только лучший по старту запуск.
- **Запуски независимы и воспроизводимы:** запуск `i` получает потомка `i` генератора через `spawn`.
- **С детерминированным способом** (`QuantilePartitioner`, `SklearnPartitioner(AgglomerativeClustering())`) мультистарт бесполезен: все запуски одинаковы.

Подробный разбор с шестью модами — в ноутбуке {doc}`«Escaping local optima with a multistart» </notebooks/examples/initializers/local-optima>`.

(user-guide-cem-em)=
### Короткий прогон `CEM`

Разбиение не знает о семействах, поэтому кластеры могут плохо им подходить. `CEM` исправляет разбиение с учётом самих семейств: относит каждую точку к самой вероятной компоненте и заново оценивает компоненты. Если взять его для короткого прогона, получится схема CEM-EM:

```python
from pysatl_mpest.estimators import CEM
from pysatl_mpest.estimators.iterative import LikelihoodBreakpointer, PriorThresholdPruner

short_cem = CEM(
    breakpointers=[LikelihoodBreakpointer(1e-6), StepBreakpointer(20)],
    pruners=[PriorThresholdPruner(0.01)],
    optimizer=ScipyNelderMead(),
)
cem_em = MultiStartRefiningInitializer(initializer, short_cem, n_init=10)
start = cem_em.initialize(X, [normal, normal, expon], random_state=42)
show(start)
show(em.fit(X, start))
```

```text
weight=0.284  Normal {'mu': -8.045, 'sigma': 0.857}
weight=0.287  Normal {'mu': -2.996, 'sigma': 0.725}
weight=0.429  Exponential {'lambda_': 0.459}
weight=0.284  Normal {'mu': -8.043, 'sigma': 0.86}
weight=0.287  Normal {'mu': -2.995, 'sigma': 0.724}
weight=0.429  Exponential {'lambda_': 0.459}
```

`PriorThresholdPruner` здесь нужен: компонента может потерять все точки. С ним такой запуск считается неудачным, и мультистарт его пропускает. Без него компонента останется в старте с ничтожным весом, и `EM` её не оживит. Какая схема лучше, emEM или CEM-EM, зависит от данных.

### Аргументы `fit`

Аргументы `fit` короткого прогона передаёт `fit_kwargs`. Настройки `ECM` и `ECME` задаются по номерам компонент, поэтому вместо словаря можно передать функцию от семейств: она вызывается на каждый `initialize` с семействами этого вызова, и один инициализатор подходит к любой смеси.

```python
from pysatl_mpest.estimators import ECM


def ecm_kwargs(families):
    # mu и sigma нормальных компонент обновляются по очереди.
    return {
        "parameter_groups": {
            j: [{"mu"}, {"sigma"}] for j, family in enumerate(families) if family.name == FamilyName.NORMAL
        }
    }


short_ecm = ECM(breakpointers=[StepBreakpointer(20)], pruners=[], optimizer=ScipyNelderMead())
ecm_start = MultiStartRefiningInitializer(initializer, short_ecm, n_init=10, fit_kwargs=ecm_kwargs)
show(ecm_start.initialize(X, [normal, normal, expon], random_state=42))
show(ecm_start.initialize(X, [expon, normal, normal], random_state=42))
```

```text
weight=0.284  Normal {'mu': -8.043, 'sigma': 0.86}
weight=0.287  Normal {'mu': -2.995, 'sigma': 0.724}
weight=0.429  Exponential {'lambda_': 0.459}
weight=0.429  Exponential {'lambda_': 0.459}
weight=0.284  Normal {'mu': -8.043, 'sigma': 0.86}
weight=0.287  Normal {'mu': -2.995, 'sigma': 0.724}
```

Со словарём `{"parameter_groups": {0: ..., 1: ...}}` второй вызов не прошёл бы: компонента 0 в нём экспоненциальная. Результат функции проверяется по сигнатуре `fit` при каждом вызове, ошибка — `TypeError`.

## Фиксированные параметры

Параметры, фиксированные через `family.view(...)`, не оцениваются ни при подборе старта, ни в `EM`:

```python
start = emem.initialize(X, [normal.view(mu=-8), normal, expon], random_state=42)
show(em.fit(X, start))
```

```text
weight=0.285  Normal {'sigma': 0.862}
weight=0.287  Normal {'mu': -2.995, 'sigma': 0.724}
weight=0.429  Exponential {'lambda_': 0.459}
```

У первой компоненты `parameters` показывает только `sigma`: среднее остаётся ровно −8. Сопоставление кластеров с семействами учитывает фиксированное значение, поэтому семейство с `mu=-8` получает левый кластер.

## Если запуск не удался

Ошибки делятся по тому, поможет ли другое разбиение:

- **`InitializationError`** — неудачное разбиение: пустой или слишком маленький кластер, нет раздачи, где каждому семейству достался подходящий кластер, старт не покрывает часть выборки. Другое разбиение может пройти, поэтому `MultiStartInitializer` такие запуски пропускает и предупреждает `RuntimeWarning` с их числом и последней причиной. Если не удались все запуски, он бросает `InitializationError` с причиной последнего. Наследник `ComponentEstimationError` значит, что по кластеру нельзя оценить компоненту.
- **`ValueError`, `TypeError`, `NotImplementedError`** — ошибки входа и настройки: точек меньше, чем нужно на все кластеры, значения выборки слишком велики или слишком близки (ошибка просит перемасштабировать данные), семейство без формул оценки. Их другое разбиение не исправит, и мультистарт их не глотает.

По умолчанию в каждом кластере должно быть не меньше $2p$ точек, где $p$ — наибольшее число свободных параметров среди семейств: так отсекаются кластеры из нескольких выбросов. Порог задаёт `min_cluster_size`. Почему вырожденные кластеры опасны для выбора старта по правдоподобию — в ноутбуке {doc}`«Degenerate data» </notebooks/examples/initializers/degenerate-data>`.

Ширину компоненты по межквартильному размаху проверяет параметр `min_relative_width` у `ClusterInitializer` (по умолчанию $10^{-6}$): компонента, которая не шире $c \cdot \mathrm{std}(X)$, отвергается. Задавайте то же значение, что у оценщика, иначе старт может оказаться уже границы оценщика; о выборе значения — в разделе {ref}`user-guide-width-bound`.

## Что дальше

- [Справочник API `initializers`](../api/initializers/index.rst) — параметры и исключения всех классов.
- [Модуль `initializers`](../design/modules/initializers/index.md) — как устроен подбор старта, как написать свой способ разбиения или сопоставитель.
- [Ноутбуки](notebooks.md) — смесь разных семейств, известная компонента, выбор числа компонент, сравнение способов разбиения.
