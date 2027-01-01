pysatl-mpest
============

``pysatl-mpest`` — библиотека Python для оценки параметров конечных смесей распределений по выборке EM-подобными
алгоритмами: :class:`~pysatl_mpest.estimators.EM`, :class:`~pysatl_mpest.estimators.CEM`,
:class:`~pysatl_mpest.estimators.ECM` и :class:`~pysatl_mpest.estimators.ECME`. Компоненты смеси —
параметрические распределения из `pysatl-core <https://github.com/PySATL/pysatl-core>`_, поэтому в одной смеси могут
сочетаться разные семейства, а начальное приближение задаётся вручную или строится по выборке
:doc:`инициализаторами <user_guide/initializers>`.

Разделы
-------

.. rst-class:: landing-cards

* :doc:`Быстрый старт <user_guide/quickstart>`

  Весь путь от выборки до оценённой смеси на одном примере.

* :doc:`Руководство пользователя <user_guide/index>`

  Установка, сборка смеси, выбор оценщика, начальное приближение, результат оценки и ноутбуки с примерами.

* :doc:`Дизайн <design/index>`

  Предметная область, архитектура, поведение ``fit`` и устройство каждого модуля.

* :doc:`Математика <math/index>`

  Модель смеси, алгоритмы EM, CEM, ECM и ECME, стратегии шага максимизации и литература.

* :doc:`API <api/index>`

  Справочник классов и функций пакетов ``core``, ``estimators``, ``optimizers`` и ``initializers``.

* :doc:`Глоссарий <glossary>`

  Короткие определения терминов документации и ссылки на их подробный разбор.

Пример
------

Оценка смеси двух нормальных распределений по выборке из 2000 наблюдений:

.. code-block:: python

   from pysatl_core.families import ParametricFamilyRegister
   from pysatl_core.types import FamilyName

   from pysatl_mpest.core import MixtureModel
   from pysatl_mpest.estimators import EM
   from pysatl_mpest.estimators.iterative import LikelihoodBreakpointer, StepBreakpointer
   from pysatl_mpest.optimizers import ScipyNelderMead

   normal = ParametricFamilyRegister.get(FamilyName.NORMAL)

   # Выборка из известной смеси и грубое начальное приближение.
   truth = MixtureModel([normal(mu=0.0, sigma=1.0), normal(mu=6.0, sigma=1.5)], weights=[0.4, 0.6])
   X = truth.generate(size=2000, random_state=0)
   start = MixtureModel([normal(mu=1.0, sigma=2.0), normal(mu=4.0, sigma=2.0)], weights=[0.5, 0.5])

   em = EM(
       breakpointers=[LikelihoodBreakpointer(1e-6), StepBreakpointer(200)],
       pruners=[],
       optimizer=ScipyNelderMead(),
   )
   result = em.fit(X, start)
   for weight, component in zip(result.weights, result):
       print(f"{weight:.3f}", {name: round(value, 3) for name, value in component.parameters.items()})

Вывод:

.. code-block:: text

   0.405 {'mu': -0.052, 'sigma': 0.972}
   0.595 {'mu': 5.978, 'sigma': 1.495}

Что происходит на каждом шаге этого примера, разобрано в :doc:`быстром старте <user_guide/quickstart>`.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: User Guide
   :titlesonly:
   :includehidden:

   user_guide/index

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Design
   :titlesonly:
   :includehidden:

   design/index

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Math
   :titlesonly:
   :includehidden:

   math/index

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: API

   api/index

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Glossary

   glossary
