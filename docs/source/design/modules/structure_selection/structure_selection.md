# Модуль `structure_selection`

Модуль будет выбирать структуру смеси по выборке: число компонент или число компонент вместе с их семействами. В коде модуля пока нет, страница описывает его согласованный дизайн. Справочника API для ненаписанного кода нет, поэтому сигнатуры приведены здесь. Выбор структуры машинным обучением сюда не входит: его дизайн пишется после экспериментов.

## Состав модуля

| Группа | Классы |
| --- | --- |
| Роли | `ComponentCountSelector` (абстрактный), `StructureSelector` (абстрактный) |
| Результаты | `ComponentCountResult`, `StructureCandidate`, `FittedStructureCandidate`, `StructureRanking` |
| Выбор числа компонент | `BootstrapLRTCountSelector`, `KDEPeaksCountSelector` |
| Выбор структуры | `CriterionStructureSelector` |
| Ошибки | `StructureSelectionError` |

Всё будет импортироваться из `pysatl_mpest.structure_selection`. Реализации разложены по ролям, как в `estimators.iterative`:

```text
structure_selection/
├── __init__.py
├── exceptions.py                 # StructureSelectionError
├── results.py                    # результаты
├── component_count_selector.py   # ComponentCountSelector
├── structure_selector.py         # StructureSelector
├── count_selectors/              # BootstrapLRTCountSelector, KDEPeaksCountSelector
└── structure_selectors/          # CriterionStructureSelector
```

Модуль будет зависеть от `core`, `pysatl-core`, `initializers`, `estimators` и двух запланированных модулей: `information_criteria` (критерии кандидатов) и `kde` (ширина окна ядерной оценки). Обратных зависимостей нет.

## Диаграмма классов

[Исходник диаграммы классов](diagrams/structure_selection.drawio "Overview, Classical selectors")

- Две роли. `ComponentCountSelector` выбирает только число компонент `k`, `StructureSelector` — ещё и семейства. Селектор структуры — частный случай селектора числа компонент: выбрав семейства, он выбрал и `k`. Поэтому любой селектор структуры годится везде, где ждут `ComponentCountSelector`.
- Роли обобщены по типу результата `ResultT`. Наследник фиксирует свой тип: у `CriterionStructureSelector` это `FittedStructureCandidate`, и по типу у его результата всегда есть смесь и значение критерия.
- Публичные `select` и `rank` общие для всех, наследник реализует только защищённые `_select` или `_rank`.

## Роли и общий `select`

```python
class ComponentCountSelector[ResultT: ComponentCountResult]:
    max_components: int
    def select(self, X, random_state=None) -> ResultT: ...
    def _select(self, X, rng) -> ResultT: ...                        # абстрактный

class StructureSelector[ResultT: StructureCandidate](ComponentCountSelector[ResultT]):
    def rank(self, X, random_state=None) -> StructureRanking[ResultT]: ...
    def _rank(self, X, rng) -> StructureRanking[ResultT]: ...        # абстрактный
```

`max_components` — обязательный параметр конструктора любого селектора, верхняя граница числа компонент. Нижней границы в ролях нет: она нужна не всем селекторам.

`StructureSelector` реализует `_select` сам: это лучший кандидат из `_rank`. Наследнику достаточно `_rank`.

Случайность — аргумент вызова `random_state`, а не поле объекта, как у `Initializer.initialize`. Общий `select` или `rank` создаёт из него генератор и передаёт в `_select` или `_rank`. Целый сид воспроизводит результат, переданный `np.random.Generator` сдвигается, `None` берёт свежую энтропию. Вложенный селектор получает дочерний генератор от внешнего, поэтому один сид воспроизводит весь выбор, включая двухэтапный. Детерминированный селектор генератор не использует.

## Результаты

Результаты — замороженные датаклассы:

```text
ComponentCountResult(k: int, mixture: MixtureModel | None)
└── StructureCandidate(families: tuple[ParametricFamily, ...], score: float | None)
    └── FittedStructureCandidate(mixture: MixtureModel, score: float)

StructureRanking[CandidateT: StructureCandidate](candidates: tuple[CandidateT, ...])
```

- `mixture` равен `None` у селекторов, которые не подгоняют смесей, например у `KDEPeaksCountSelector`.
- У `StructureCandidate` число компонент не передаётся, а вычисляется: `k = len(families)`. Так `k` и семейства не могут разойтись.
- `families` — кортеж, а не множество: семейства могут повторяться, и `families[j]` — семейство компоненты `j` смеси.
- Порядок `candidates` — контракт: лучший кандидат первый, `best` возвращает его. `score` сравним только внутри одного ранжирования, а его смысл задаёт селектор: у `CriterionStructureSelector` это значение критерия, и меньше — лучше. У селектора без оценки `score` равен `None`.
- Кандидаты, которые не удалось подогнать, в ранжирование не попадают.

## `CriterionStructureSelector`

Перебирает наборы семейств из заданного множества, подгоняет смесь для каждого набора и ранжирует наборы по информационному критерию (STRUC-09, STRUC-10, STRUC-13).

| Параметр | Тип | Смысл |
| --- | --- | --- |
| `criterion` | `InformationCriterion` | Критерий кандидата из `information_criteria` |
| `pool` | `set[ParametricFamily]` | Семейства, из которых собираются наборы |
| `min_components` | `int`, по умолчанию 1 | Нижняя граница числа компонент; при `min_components == max_components` число компонент задано |
| `max_components` | `int` | Верхняя граница, параметр роли |
| `count_selector` | `ComponentCountSelector \| None`, по умолчанию `None` | Первый этап двухэтапного выбора |
| `initializer` | `Initializer` | Подгонка кандидата |
| `estimator` | `BaseEstimator \| None`, по умолчанию `None` | Уточнение старта оценщиком смеси |
| `fit_kwargs` | как у `RefiningInitializer` | Аргументы `fit` оценщика; только вместе с `estimator` |

[Исходник схемы вызовов](diagrams/structure_selection.drawio "Sequence: select of CriterionStructureSelector")

### Кандидаты

Кандидат — мультимножество семейств из `pool`: семейства повторяются, порядок не важен («нормальное + Вейбулла» и «Вейбулла + нормальное» — один кандидат). Перебираются все размеры от `min_components` до `max_components`. При $m$ семействах в пуле число кандидатов

$$
N = \sum_{k = k_{\min}}^{k_{\max}} \binom{m + k - 1}{k}.
$$

При пяти семействах и не более чем пяти компонентах это 251 кандидат. Если кандидатов больше 100, `rank` предупреждает об этом `UserWarning` до подгонки.

В `pool` допускаются только семейства из реестра `pysatl-core`, представления `family.view(...)` отклоняются. Выбор структуры с фиксированными параметрами не поддерживается: представления — новые объекты при каждом вызове, и одинаковые представления попали бы в пул дважды. Зарегистрированное семейство — один объект, поэтому множество различает семейства правильно. Пул упорядочивается по имени семейства, в этом порядке строятся кандидаты и записываются их `families`.

### Двухэтапный выбор

С `count_selector` число компонент сначала выбирается дёшево, а семейства перебираются только при найденном $\hat k$ (STRUC-26). При пяти семействах и $\hat k = 3$ кандидатов 35 вместо 251. Первым этапом может быть любой `ComponentCountSelector`, в том числе другой селектор структуры. Смесь первого этапа не используется. Если $\hat k$ вне `[min_components, max_components]`, бросается `StructureSelectionError`. Ошибку первого этапа второй этап не исправит.

### Подгонка кандидата

Кандидат подгоняется `initializer`. С `estimator` селектор оборачивает их в `RefiningInitializer(initializer, estimator, fit_kwargs=fit_kwargs)`, без него берёт результат `initializer` как есть. `fit_kwargs` без `estimator` — `ValueError`.

Мультистарт передаётся целиком в `initializer`, без `estimator`: `initializer=MultiStartRefiningInitializer(ClusterInitializer(...), EM(...), n_init)`. Пара `initializer` и `estimator` уточняет один старт: с `MultiStartInitializer` в роли `initializer` уточнялся бы только лучший по стартовому правдоподобию запуск.

Каждый кандидат получает свой дочерний генератор. Результат кандидата не зависит от порядка подгонки, поэтому подгонку можно будет распараллелить, не меняя результата.

Кандидат, на котором подгонка бросила `InitializationError` (в том числе когда оценщик с pruners удалил компоненту) или критерий бросил `InformationCriterionError`, отбрасывается. Остальные ошибки пробрасываются. Если не подогнан ни один кандидат, бросается `StructureSelectionError`.

### Ранжирование

Кандидаты упорядочиваются по значению критерия. Ничьи разрешаются по очереди: меньше компонент, затем меньше свободных параметров, затем порядок имён семейств.

## `BootstrapLRTCountSelector`

Выбирает число компонент последовательной проверкой «$k$ компонент против $k + 1$» по отношению правдоподобий. Распределение статистики оценивается параметрическим бутстрепом, потому что теорема Уилкса для смесей не выполняется (STRUC-11, McLachlan, 1987).

| Параметр | Тип | Смысл |
| --- | --- | --- |
| `family` | `ParametricFamily` | Семейство всех компонент; представления отклоняются, как в `pool` |
| `n_bootstrap` | `int` | Число бутстреп-выборок на одну проверку |
| `alpha` | `float` | Уровень значимости |
| `initializer`, `estimator`, `fit_kwargs` | | Подгонка, как у `CriterionStructureSelector` |

Семейство одно: тест сравнивает вложенные модели, а смеси разных семейств не вложены друг в друга. Алгоритм проверки проектируется вместе с реализацией.

## `KDEPeaksCountSelector`

Оценивает число компонент как число локальных максимумов ядерной оценки плотности с гауссовым ядром (STRUC-24). Смесей не подгоняет, поэтому намного дешевле перебора и подходит для первого этапа двухэтапного выбора.

| Параметр | Тип | Смысл |
| --- | --- | --- |
| `bandwidth` | `float \| BandwidthSelector` | Ширина окна: число или правило её выбора из модуля `kde` |

[Исходник схемы вызовов](diagrams/structure_selection.drawio "Sequence: select of KDEPeaksCountSelector")

Оценка строится на внутренней сетке, параметра для сетки нет. Результат — `ComponentCountResult(k, mixture=None)`. Если пиков больше `max_components`, бросается `StructureSelectionError`. Пики по высоте не фильтруются: значимость пиков проверяет тест числа мод (STRUC-25), он запланирован после первого выпуска.

Для унимодальных семейств число пиков оценивает число компонент снизу: близкие компоненты сливаются в один пик. U-образная компонента, например бета-распределение с обоими параметрами меньше единицы, даёт больше одного пика. Стандартные правила ширины окна настроены на точность оценки плотности и на многомодальных данных склонны пересглаживать.

## Ошибки

`StructureSelectionError` наследует `Exception` и означает, что выбор не удался на этих данных:

- $\hat k$ первого этапа вне `[min_components, max_components]`;
- не подогнан ни один кандидат;
- пиков ядерной оценки больше `max_components`.

Ошибки входа и конфигурации — `ValueError` и `TypeError`, например представление семейства в `pool` или `fit_kwargs` без `estimator`.

## Как расширить

- **Селектор числа компонент** — наследник `ComponentCountSelector` с `_select`.
- **Селектор структуры** — наследник `StructureSelector` с `_rank`. Он сразу годится и как селектор числа компонент, в том числе как `count_selector`.
- **Подробности результата**, например p-значения проверок бутстрепа, — подкласс результата, которым наследник параметризует роль. Через общий `select` подкласс виден по типу.
- **Критерий** добавляется в `information_criteria`, **правило ширины окна** — в `kde`.

## Ограничения

- Только одномерные выборки.
- Число кандидатов растёт быстро, а бутстреп подгоняет по две смеси на каждую бутстреп-выборку. Параллельной подгонки пока нет.
- Фиксированные параметры семейств не поддерживаются.
- `EM` не двигает границы носителя `ContinuousUniform`, поэтому выбор со смесями равномерных компонент ненадёжен.
- Кандидат с лишней компонентой может сесть на совпадающие значения выборки и завысить правдоподобие. От этого защищает граница ширины компоненты, которую задаёт `min_relative_width` в инициализаторе и оценщике.
