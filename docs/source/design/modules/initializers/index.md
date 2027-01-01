# Модуль `initializers`

Модуль строит начальную `MixtureModel` по выборке `X` и списку семейств `families`, по одному на компоненту. Результат — старт для `fit` оценщиков `EM`, `CEM`, `ECM`, `ECME`. Сигнатуры, параметры и тексты ошибок — в [справочнике API](../../../api/initializers/index.rst).

```{toctree}
:hidden:
:maxdepth: 1

cluster/cluster
```

## Состав модуля

| Группа | Классы |
| --- | --- |
| Инициализаторы | `Initializer` (абстрактный), `ClusterInitializer`, `MultiStartInitializer`, `RefiningInitializer`, `MultiStartRefiningInitializer` |
| Роли `ClusterInitializer` | `Partitioner`, `ComponentEstimator`, `Matcher` и их реализации, протокол `ComponentTable` |
| Ошибки | `InitializationError`, `ComponentEstimationError` |

Всё импортируется из `pysatl_mpest.initializers`. В корне пакета лежат инициализаторы и ошибки, в `cluster/` — роли `ClusterInitializer`, они описаны на странице [«Модуль `initializers.cluster`»](cluster/cluster.md).

Модуль зависит от `core`, `pysatl-core` и `scipy`. scikit-learn нужен только `SklearnPartitioner` и ставится extra `pysatl-mpest[sklearn]`. От `estimators` зависят только `RefiningInitializer` и фасад над ним `MultiStartRefiningInitializer`, оба — лишь от `BaseEstimator`; обратной зависимости нет. Обращения к внутреннему устройству семейств `pysatl-core` вынесены в `core/_components.py`.

## Диаграмма классов

[Исходник диаграммы классов](diagrams/initializers.drawio "Overview")

- `Initializer.initialize` общий для всех и помечен `@final`, наследник реализует только `_initialize`. Поэтому гарантии результата одинаковы для любого инициализатора, в том числе пользовательского.
- `MultiStartInitializer` и `RefiningInitializer` оборачивают любой `Initializer` и комбинируются вложением.
- `MultiStartRefiningInitializer` — фасад: собирает обе обёртки в одном порядке и делегирует им `_initialize`.
- `ClusterInitializer` получает роли в конструкторе; их классы — на листе `Cluster`.

## Общий `initialize`

`Initializer.initialize` — шаблонный метод: проверяет вход, создаёт генератор, вызывает `_initialize` и проверяет результат. Наследник получает одномерную выборку конечных значений, в которой точек не меньше, чем семейств, и должен вернуть смесь из `k = len(families)` компонент, где компонента `j` принадлежит семейству `families[j]`, а `loglikelihood(X)` конечен. На порядок компонент опираются настройки по номеру — `parameter_groups` у `ECM` и стратегии у `ECME`.

Случайность — аргумент вызова `random_state`, а не поле объекта: так инициализатор не хранит состояния, и мультистарт передаёт каждому запуску свой генератор. Целый сид воспроизводит результат независимо от прошлых вызовов, переданный `np.random.Generator` сдвигается, `None` берёт свежую энтропию. Наследник берёт случайность только из переданного генератора.

## `ClusterInitializer`

`ClusterInitializer` делит выборку на `k` кластеров (`Partitioner`), выбирает, какой кластер достаётся какому семейству (`Matcher`), и собирает смесь; компоненты по кластерам оценивает `ComponentEstimator`, вес компоненты — доля точек кластера. Сопоставитель сравнивает пары «семейство — кластер» по уже оценённым компонентам, поэтому оценка идёт по ходу сопоставления, а не после него. Объект не хранит состояния между вызовами, поэтому его можно вызывать многократно, в том числе из мультистарта. Устройство схемы и ролей — на странице [«Модуль `initializers.cluster`»](cluster/cluster.md).

## Ошибки

Исключения разделены по тому, поможет ли другое разбиение:

- `InitializationError` и его наследник `ComponentEstimationError` — неудачное разбиение: маленький кластер, нет допустимого назначения кластеров, выбранную компоненту нельзя оценить, смесь не покрывает выборку. Такие запуски пропускает `MultiStartInitializer`. Класс наследует `Exception`, а не `ValueError`, чтобы `except ValueError` его не перехватывал.
- Остальное пробрасывается: ошибки входа и конфигурации (`ValueError`, `TypeError`, в том числе неверный результат функции `fit_kwargs`), неподдерживаемое семейство (`NotImplementedError`), ошибки в коде ролей. Другое разбиение их не исправит.

## Мультистарт и уточнение

Две обёртки над любым `Initializer` и фасад, который собирает их в схему emEM.

### `MultiStartInitializer`

`MultiStartInitializer` вызывает вложенный инициализатор `n_init` раз и возвращает смесь с наибольшим `loglikelihood(X)`. Запуски получают независимые генераторы `rng.spawn(n_init)` и воспроизводятся по целому сиду. Запуск с `InitializationError` пропускается, о пропусках сообщает `RuntimeWarning`; если упали все запуски, бросается `InitializationError`.

### `RefiningInitializer`

`RefiningInitializer` доводит старт вложенного инициализатора оценщиком смеси и возвращает результат `estimator.fit`. Вложенный в `MultiStartInitializer`, он заставляет мультистарт сравнивать запуски по итогу оценщика, а не по стартовому правдоподобию; с коротким `EM` это схема emEM. Если оценщик с pruners удалил компоненту, `RefiningInitializer` бросает `InitializationError`, и мультистарт пропускает запуск.

#### Аргументы `fit`

`fit_kwargs` задаётся в одной из двух форм:

- **словарь** — одни и те же аргументы на каждый вызов; имена сверяются с сигнатурой `fit` при создании;
- **функция от семейств** — вызывается на каждый `initialize` с кортежем семейств вызова в порядке компонент результата, до построения старта; её результат должен быть словарём, подходящим к сигнатуре `fit`, иначе `TypeError`.

Функция нужна потому, что настройки `ECM.fit` и `ECME.fit` (`parameter_groups`, `q_indices_raw`, `odl_indices_raw`) индексируются по номерам компонент, а семейства становятся известны только в `initialize`. Со словарём один `RefiningInitializer` с `ECM` годится для одной смеси, с функцией — для любой. Функция вызывается до старта, чтобы ошибка настройки не зависела от удачи запуска.

### `MultiStartRefiningInitializer`

`MultiStartRefiningInitializer(initializer, estimator, n_init, *, fit_kwargs=None)` — фасад над вложением `MultiStartInitializer(RefiningInitializer(initializer, estimator, fit_kwargs=fit_kwargs), n_init)`, поведение у них одинаковое. Он фиксирует порядок обёрток: обратное вложение `RefiningInitializer(MultiStartInitializer(...), estimator)` уточняет только лучший по стартовому правдоподобию запуск. С коротким `EM` это схема emEM; длину короткого прогона задают breakpointers оценщика.

## Как расширить

- Инициализатор другого устройства — наследник `Initializer` с `_initialize`. Проверки входа и результата сделает общий `initialize`, мультистарт и уточнение работают с ним без изменений.
- Способ разбиения, сопоставитель, оценщик компоненты — роли `ClusterInitializer`, см. [«Модуль `initializers.cluster`»](cluster/cluster.md).

## Ограничения

- Только одномерные выборки.
- Старт `ContinuousUniform` — диапазон кластера, а EM границы носителя только сужает.
- Мультистарт по итогу оценщика смеси тянется к вырожденным решениям: проверки вырожденности применяются только к старту, а после оценщика защищает лишь граница ширины $c \cdot \mathrm{std}(X)$ в M-шаге, где $c$ задаёт `min_relative_width` (по умолчанию $10^{-6}$). Она убирает численное схлопывание, но не мешает компоненте на атоме данных выиграть сравнение.
