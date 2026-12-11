{# templates/autosummary/class.rst #}
{# The methods of a class are listed by the ".. autosummary::" block of the Methods section of its docstring.
   The stub generator of autosummary reads only the text of the source files, not the docstrings of autoclass,
   but it reads the docstring of the object named on an automodule line. The comment below names the class on
   such a line: docutils ignores the comment, and the generator creates the pages of the methods before the
   sources are read, at the paths that the block in the docstring links to. #}
{{ name | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ fullname }}
   :show-inheritance:

..
   .. automodule:: {{ fullname }}
