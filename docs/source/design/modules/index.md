# Модули
**Назначение:** показать, из каких модулей состоит библиотека, что делает каждый и где о нём читать.

```{toctree}
:hidden:
:maxdepth: 1

core/core
optimizers/optimizers
estimators/index
initializers/index
structure_selection/index
information_criteria/information_criteria
kde/kde
```

## Список модулей

| Модуль | Что делает | Статус |
| --- | --- | --- |
| [`core`](core/core.md) | Модель смеси `MixtureModel` поверх распределений `pysatl-core` | Готово |
| [`optimizers`](optimizers/optimizers.md) | Численные оптимизаторы для M-шага | Готово |
| [`estimators`](estimators/index.md) | Готовые оценщики `EM`, `CEM`, `ECM`, `ECME` | Готово |
| [`estimators.iterative`](estimators/iterative/iterative.md) | Итерационный конвейер: шаги, критерии остановки, удаление компонент, история | Готово |
| [`initializers`](initializers/index.md) | Подбор начальных параметров по выборке | Готово |
| [`estimators.direct`](estimators/direct/direct.md) | Неитерационные оценщики | Запланировано |
| [`structure_selection`](structure_selection/index.md) | Выбор числа компонент и их семейств | Готово |
| [`information_criteria`](information_criteria/information_criteria.md) | Информационные критерии подогнанной смеси: AIC, BIC, CAIC, ICL | Готово |
| [`kde`](kde/kde.md) | Ядерная оценка плотности и выбор ширины окна | Готово |

Зависимости между модулями показаны на странице [«Архитектура»](../architecture.md). Читать удобно в порядке зависимостей: `core`, `optimizers`, `estimators`, `estimators.iterative`, `initializers`, `information_criteria`, `kde`, `structure_selection`.

## Устройство страниц

Страница реализованного модуля описывает код как он есть и состоит из одних и тех же разделов: состав модуля по ролям, диаграмма классов, устройство его частей и принятые решения, как расширить модуль и ограничения. Сигнатуры и параметры на ней не повторяются — они в [справочнике API](../../api/index.rst), а планы развития — в ишью проекта. Страница запланированного модуля — короткая заглушка, а пока модуль проектируется — его дизайн с сигнатурами: справочника API для ненаписанного кода ещё нет. После реализации сигнатуры уходят в справочник.
