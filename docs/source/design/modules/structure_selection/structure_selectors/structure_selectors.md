# Модуль `structure_selection.structure_selectors`

Модуль будет содержать селекторы структуры. Они выбирают число компонент вместе с семействами. Это наследники роли `StructureSelector`, она и результаты описаны на странице [«Модуль `structure_selection`»](../index.md). Пока селектор один — `CriterionStructureSelector`.

## Диаграмма классов

[Исходник диаграммы классов](diagrams/structure_selectors.drawio "Structure selectors")

- `CriterionStructureSelector` привязывает `ResultT` к `FittedStructureCandidate`: у каждого его кандидата есть смесь и значение критерия.
- Первый этап двухэтапного выбора — любой `ComponentCountSelector`, необязательная агрегация `count_selector`.

## `CriterionStructureSelector`

Перебирает наборы семейств из заданного множества, подгоняет смесь для каждого набора и ранжирует наборы по информационному критерию (STRUC-09, STRUC-10, STRUC-13).

| Параметр | Тип | Смысл |
| --- | --- | --- |
| `criterion` | `InformationCriterion` | Критерий кандидата из [`information_criteria`](../../information_criteria/information_criteria.md) |
| `pool` | `set[ParametricFamily]` | Семейства, из которых собираются наборы |
| `min_components` | `int`, по умолчанию 1 | Нижняя граница числа компонент; при `min_components == max_components` число компонент задано |
| `max_components` | `int` | Верхняя граница, параметр роли |
| `count_selector` | `ComponentCountSelector \| None`, по умолчанию `None` | Первый этап двухэтапного выбора |
| `initializer` | `Initializer` | Подгонка кандидата |
| `estimator` | `BaseEstimator \| None`, по умолчанию `None` | Уточнение старта оценщиком смеси |
| `fit_kwargs` | как у `RefiningInitializer` | Аргументы `fit` оценщика; только вместе с `estimator` |

[Исходник схемы вызовов](diagrams/structure_selectors.drawio "Sequence: select of CriterionStructureSelector")

### Кандидаты

Кандидат — мультимножество семейств из `pool`: семейства повторяются, порядок не важен («нормальное + Вейбулла» и «Вейбулла + нормальное» — один кандидат). Перебираются все размеры от `min_components` до `max_components`. При $m$ семействах в пуле число кандидатов

$$
N = \sum_{k = k_{\min}}^{k_{\max}} \binom{m + k - 1}{k}.
$$

При пяти семействах и не более чем пяти компонентах это 251 кандидат. Если кандидатов больше 100, `rank` предупреждает об этом `UserWarning` до подгонки.

В `pool` допускаются только семейства из реестра `pysatl-core`, представления `family.view(...)` отклоняются. Выбор структуры с фиксированными параметрами не поддерживается: представления — новые объекты при каждом вызове, и одинаковые представления попали бы в пул дважды. Зарегистрированное семейство — один объект, поэтому множество различает семейства правильно. Пул упорядочивается по имени семейства, в этом порядке строятся кандидаты и записываются их `families`.

### Двухэтапный выбор

С `count_selector` число компонент сначала выбирается дёшево, а семейства перебираются только при найденном $\hat k$ (STRUC-26). При пяти семействах и $\hat k = 3$ кандидатов 35 вместо 251. Первым этапом может быть любой `ComponentCountSelector`, в том числе другой селектор структуры или селектор со страницы [«Модуль `structure_selection.count_selectors`»](../count_selectors/count_selectors.md). Смесь первого этапа не используется. Если $\hat k$ вне `[min_components, max_components]`, бросается `StructureSelectionError`. Ошибку первого этапа второй этап не исправит.

### Подгонка кандидата

Кандидат подгоняется `initializer`. С `estimator` селектор оборачивает их в `RefiningInitializer(initializer, estimator, fit_kwargs=fit_kwargs)`, без него берёт результат `initializer` как есть. `fit_kwargs` без `estimator` — `ValueError`.

Мультистарт передаётся целиком в `initializer`, без `estimator`: `initializer=MultiStartRefiningInitializer(ClusterInitializer(...), EM(...), n_init)`. Пара `initializer` и `estimator` уточняет один старт: с `MultiStartInitializer` в роли `initializer` уточнялся бы только лучший по стартовому правдоподобию запуск.

Каждый кандидат получает свой дочерний генератор. Результат кандидата не зависит от порядка подгонки, поэтому подгонку можно будет распараллелить, не меняя результата.

Кандидат, на котором подгонка бросила `InitializationError` (в том числе когда оценщик с pruners удалил компоненту) или критерий бросил `InformationCriterionError`, отбрасывается. Остальные ошибки пробрасываются. Если не подогнан ни один кандидат, бросается `StructureSelectionError`.

### Ранжирование

Кандидаты упорядочиваются по значению критерия. Ничьи разрешаются по очереди: меньше компонент, затем меньше свободных параметров, затем порядок имён семейств.

## Ограничения

- Число кандидатов растёт быстро: при пяти семействах и не более чем пяти компонентах их 251, и каждый подгоняется заново.
