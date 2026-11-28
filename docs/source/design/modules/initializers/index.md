# Модуль `initializers`

Модуль строит начальную `MixtureModel` по выборке `X` и списку семейств `families`, по одному на компоненту. Результат — старт для `fit` оценщиков `EM`, `ECM`, `ECME`. Сигнатуры, параметры и тексты ошибок — в [справочнике API](../../../api/initializers/index.rst).

```{toctree}
:hidden:
:maxdepth: 1

cluster/cluster
```

## Состав модуля

| Назначение | Классы |
| --- | --- |
| Инициализаторы | `Initializer` (абстрактный), `ClusterInitializer`, `MultiStartInitializer`, `RefiningInitializer` |
| Роли `ClusterInitializer` | `Partitioner`, `ComponentEstimator`, `Matcher` и их реализации, протокол `ComponentTable` |
| Ошибки | `InitializationError`, `ComponentEstimationError` |

Всё импортируется из `pysatl_mpest.initializers`. В корне пакета лежат инициализаторы и ошибки, в подпакете `cluster/` — роли `ClusterInitializer`, они описаны на странице [«Подпакет `initializers.cluster`»](cluster/cluster.md).

Модуль зависит от `core`, `pysatl-core` и `scipy`. scikit-learn нужен только `SklearnPartitioner` и ставится extra `pysatl-mpest[sklearn]`. От `estimators` зависит один `RefiningInitializer`, обратной зависимости нет. Обращения к внутреннему устройству семейств `pysatl-core` вынесены в `core/_components.py`.

## Диаграмма классов

[Исходник диаграммы классов](diagrams/initializers.drawio "Overview")

- `Initializer.initialize` общий для всех и помечен `@final`, наследник реализует только `_initialize`. Поэтому гарантии результата одинаковы для любого инициализатора, в том числе пользовательского.
- `MultiStartInitializer` и `RefiningInitializer` оборачивают любой `Initializer` и комбинируются вложением.
- `ClusterInitializer` получает роли в конструкторе и не владеет ими; классы ролей показаны на листе `Cluster`.

## Общий `initialize`

`Initializer.initialize` проверяет вход, создаёт генератор, вызывает `_initialize` и проверяет результат:

- **Вход:** `families` — непустой список `ParametricFamily`, `X` — одномерная выборка конечных значений, точек не меньше, чем семейств.
- **Результат:** в смеси `k = len(families)` компонент, компонента `j` принадлежит семейству `families[j]`, и `loglikelihood(X)` конечен. На порядок компонент опираются настройки по номеру — `parameter_groups` у `ECM` и стратегии у `ECME`.
- **Случайность** — аргумент вызова `random_state`, а не поле объекта. Целый сид воспроизводит результат независимо от прошлых вызовов, переданный `np.random.Generator` сдвигается, `None` берёт свежую энтропию.

## `ClusterInitializer`

`ClusterInitializer` строит старт в три шага: делит выборку на `k` кластеров (`Partitioner`), решает, какой кластер достаётся какому семейству (`Matcher`), и оценивает каждую компоненту по её кластеру (`ComponentEstimator`); вес компоненты — доля точек кластера. Объект не хранит состояния между вызовами, поэтому его можно вызывать многократно, в том числе из мультистарта. Устройство схемы и ролей — на странице [«Подпакет `initializers.cluster`»](cluster/cluster.md).

## Ошибки

Исключения разделены по тому, поможет ли другое разбиение:

- `InitializationError` и его наследник `ComponentEstimationError` — неудачное разбиение: маленький кластер, нет подходящей раздачи кластеров, выбранную компоненту нельзя оценить, смесь не покрывает выборку. Такие запуски пропускает `MultiStartInitializer`. Класс наследует `Exception`, а не `ValueError`, чтобы `except ValueError` его не перехватывал.
- Остальное пробрасывается: ошибки входа и конфигурации (`ValueError`, `TypeError`), неподдерживаемое семейство (`NotImplementedError`), отсутствие scikit-learn (`ImportError`), ошибки в коде ролей. Другое разбиение их не исправит.

## Мультистарт и уточнение

`MultiStartInitializer` вызывает вложенный инициализатор `n_init` раз и возвращает смесь с наибольшим `loglikelihood(X)`. Запуски получают независимые генераторы `rng.spawn(n_init)` и воспроизводятся по целому сиду. Запуск с `InitializationError` пропускается, о пропусках сообщает `RuntimeWarning`; если упали все запуски, бросается `InitializationError`.

`RefiningInitializer` доводит старт вложенного инициализатора оценщиком смеси и возвращает результат `estimator.fit`. Внутри мультистарта он сравнивает запуски по итогу оценщика, а не по стартовому правдоподобию: например, короткий `EM` на 20 итераций даёт схему emEM. Отдельного класса для этой комбинации нет, она собирается вложением двух обёрток. Если оценщик с pruners удалил компоненту, `RefiningInitializer` бросает `InitializationError`, и мультистарт пропускает запуск.

## Как расширить

- **Инициализатор другого устройства** — наследник `Initializer` с `_initialize`. Проверки входа и результата сделает общий `initialize`, мультистарт и уточнение работают с ним без изменений.
- **Способ разбиения, сопоставитель, оценщик компоненты** — роли `ClusterInitializer`, см. [«Подпакет `initializers.cluster`»](cluster/cluster.md).

## Ограничения

- Только одномерные выборки.
- Старт `ContinuousUniform` — диапазон кластера, а EM границы носителя только сужает.
- Мультистарт по итогу оценщика смеси тянется к вырожденным решениям: после оценщика от них защищает только порог M-шага.
