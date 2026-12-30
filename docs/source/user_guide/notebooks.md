# Ноутбуки
**Назначение:** собрать ноутбуки с примерами: их код выполняется при сборке документации, поэтому графики и числа на страницах соответствуют текущей версии библиотеки.

Ноутбуки лежат в каталоге [`notebooks/`](https://github.com/PySATL/pysatl-mpest/tree/main/notebooks) репозитория и написаны на английском. Чтобы запустить их у себя, установите зависимости разработки (`poetry install`) и откройте ноутбук в Jupyter.

## Главы руководства

```{toctree}
:maxdepth: 1

../notebooks/user_guide/01-mixture-api
../notebooks/user_guide/02-estimators-api
../notebooks/user_guide/03-pipeline-api
../notebooks/user_guide/04-initializers-api
../notebooks/user_guide/05-structure-selection-api
```

## Примеры: начальное приближение

```{toctree}
:maxdepth: 1

../notebooks/examples/initializers/local-optima
../notebooks/examples/initializers/heterogeneous-mixture
../notebooks/examples/initializers/known-component
../notebooks/examples/initializers/degenerate-data
../notebooks/examples/initializers/custom-partitioner
../notebooks/examples/initializers/partitioner-benchmark
```

## Примеры: выбор структуры

```{toctree}
:maxdepth: 1

../notebooks/examples/structure_selection/choosing-k
```
