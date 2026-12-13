# Модуль `structure_selection`

Модуль будет выбирать структуру смеси по выборке: число компонент или число компонент вместе с их семействами. В коде модуля пока нет, страница описывает его согласованный дизайн. Справочника API для ненаписанного кода нет, поэтому сигнатуры приведены здесь и на подстраницах. Выбор структуры машинным обучением сюда не входит: его дизайн пишется после экспериментов.

Здесь описаны роли и результаты, общие для всех селекторов. Готовые селекторы описаны на подстраницах: [«Модуль `structure_selection.count_selectors`»](count_selectors/count_selectors.md) и [«Модуль `structure_selection.structure_selectors`»](structure_selectors/structure_selectors.md).

```{toctree}
:hidden:
:maxdepth: 1

count_selectors/count_selectors
structure_selectors/structure_selectors
```

## Состав модуля

| Группа | Классы |
| --- | --- |
| Роли | `ComponentCountSelector` (абстрактный), `StructureSelector` (абстрактный) |
| Результаты | `ComponentCountResult`, `StructureCandidate`, `FittedStructureCandidate`, `StructureRanking` |
| Выбор числа компонент | `BootstrapLRTCountSelector`, `KDEPeaksCountSelector` — [подстраница](count_selectors/count_selectors.md) |
| Выбор структуры | `CriterionStructureSelector` — [подстраница](structure_selectors/structure_selectors.md) |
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

Модуль будет зависеть от `core`, `pysatl-core`, `initializers`, `estimators`, [`information_criteria`](../information_criteria/information_criteria.md) (критерии кандидатов) и [`kde`](../kde/kde.md) (ширина окна ядерной оценки). Обратных зависимостей нет.

## Диаграмма классов

[Исходник диаграммы классов](diagrams/structure_selection.drawio "Overview")

- Две роли. `ComponentCountSelector` выбирает только число компонент `k`, `StructureSelector` — ещё и семейства. Селектор структуры — частный случай селектора числа компонент: выбрав семейства, он выбрал и `k`. Поэтому любой селектор структуры годится везде, где ждут `ComponentCountSelector`.
- Роли обобщены по типу результата `ResultT`. Наследник фиксирует свой тип: у `CriterionStructureSelector` это `FittedStructureCandidate`, и по типу у его результата всегда есть смесь и значение критерия. Привязки `ResultT` готовых селекторов показаны на диаграммах подстраниц.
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

`max_components` — обязательный параметр конструктора любого селектора, верхняя граница числа компонент. Нижней границы в ролях нет: она нужна не всем селекторам. Если это не целое положительное число, конструктор бросает `ValueError`.

`StructureSelector` реализует `_select` сам: это лучший кандидат из `_rank`. Наследнику достаточно `_rank`.

Случайность — аргумент вызова `random_state`, а не поле объекта, как у `Initializer.initialize`. Общий `select` или `rank` создаёт из него генератор и передаёт в `_select` или `_rank`. Целый сид воспроизводит результат, переданный `np.random.Generator` сдвигается, `None` берёт свежую энтропию. Вложенный селектор получает дочерний генератор от внешнего, поэтому один сид воспроизводит весь выбор, включая двухэтапный. Детерминированный селектор генератор не использует.

Перед `_select` или `_rank` общий метод проверяет выборку: она одномерная, непустая, все значения конечные. Иначе бросается `ValueError`. Наследник получает доступную только для чтения копию `float64`.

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
- Порядок `candidates` — контракт: лучший кандидат первый, `best` возвращает его. Пустое ранжирование создать нельзя: `ValueError`. `score` сравним только внутри одного ранжирования, а его смысл задаёт селектор: у `CriterionStructureSelector` это значение критерия, и меньше — лучше. У селектора без оценки `score` равен `None`.
- Кандидаты, которые не удалось подогнать, в ранжирование не попадают.

## Ошибки

`StructureSelectionError` наследует `Exception` и означает, что выбор не удался на этих данных. Когда её бросает каждый селектор, сказано на его подстранице: например, когда не подогнан ни один кандидат или пиков ядерной оценки больше `max_components`.

Ошибки входа и конфигурации — `ValueError` и `TypeError`, например представление семейства в `pool` или `fit_kwargs` без `estimator`.

## Как расширить

- **Селектор числа компонент** — наследник `ComponentCountSelector` с `_select`.
- **Селектор структуры** — наследник `StructureSelector` с `_rank`. Он сразу годится и как селектор числа компонент, в том числе как `count_selector`.
- **Подробности результата**, например p-значения проверок бутстрепа, — подкласс результата, которым наследник параметризует роль. Через общий `select` подкласс виден по типу.
- **Критерий** добавляется в [`information_criteria`](../information_criteria/information_criteria.md), **правило ширины окна** — в [`kde`](../kde/kde.md).

## Ограничения

- Только одномерные выборки.
- Селекторы, которые подгоняют смеси, работают долго, а параллельной подгонки пока нет.
- Фиксированные параметры семейств не поддерживаются.
- `EM` не двигает границы носителя `ContinuousUniform`, поэтому выбор со смесями равномерных компонент ненадёжен.
- Смесь с лишней компонентой может сесть на совпадающие значения выборки и завысить правдоподобие. От этого защищает граница ширины компоненты, которую задаёт `min_relative_width` в инициализаторе и оценщике.
