# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import sys
import tomllib

sys.path.insert(0, os.path.abspath("../../"))
sys.path.insert(0, os.path.abspath("./_ext"))

project = "pysatl-mpest"
copyright = "2025–2026, Danil Totmyanin, Anton Kazancev"
author = "Danil Totmyanin, Anton Kazancev"
# The version of the package, so that the documentation never names another one.
with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml"), "rb") as _pyproject:
    release = tomllib.load(_pyproject)["tool"]["poetry"]["version"]
version = release
language = "ru"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "myst_nb",
    "sphinx.ext.mathjax",
    "sphinxcontrib.mermaid",
    "sphinx.ext.autosummary",
    "drawio_viewer",
    "sphinxcontrib.bibtex",
    "sphinx_proof",
]

autodoc_typehints = "description"
napoleon_use_param = True
napoleon_use_ivar = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_preprocess_types = False
napoleon_custom_sections = [
    ("Methods", "rubric"),  # или оставить пустым, если хочешь полностью свой RST
]

autosummary_generate = True
add_module_names = False
templates_path = ["_templates"]
exclude_patterns = ["**/.ipynb_checkpoints"]

# -- Myst Parser config --

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
]

# -- MyST-NB: the notebooks of notebooks/ (linked as source/notebooks) are executed during the build --

# PYSATL_DOCS_NB_EXECUTION=off builds the notebook pages without running them, for quick local builds.
nb_execution_mode = os.environ.get("PYSATL_DOCS_NB_EXECUTION", "force")
nb_execution_raise_on_error = True
# Seconds per cell, the default of nbmake that runs the same notebooks in CI.
nb_execution_timeout = 300

# -- Bibliography and math --

bibtex_bibfiles = ["math/references.bib"]
bibtex_reference_style = "author_year"
bibtex_foot_reference_style = "foot"
bibtex_default_style = "plain"

math_numfig = True
math_eqref_format = "({number})"
numfig = True


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_show_sourcelink = False
html_favicon = "_static/favicon.svg"
html_theme_options = {
    "logo": {
        "image_light": "_static/logo-light.svg",
        "image_dark": "_static/logo-dark.svg",
        "alt_text": "pysatl-mpest — главная страница",
    },
}
html_css_files = ["navigation.css", "inline-code.css", "landing.css"]
html_js_files = ["navigation-early.js", ("navigation.js", {"defer": "defer"})]
mermaid_init_js = """
import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.esm.min.mjs'

const make_config = () => {
  let prefersDark = localStorage.getItem('theme') === 'dark' || (localStorage.getItem('theme') === null && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches)
  return({
    startOnLoad:false,
    darkMode: prefersDark,
    theme: prefersDark ? "dark" : "default"
  })
}

const init_mermaid = () => {
    let graphs = document.querySelectorAll(".mermaid");
    [...graphs].forEach((element) => {
        if (!element.hasAttribute("data-source")) {
            element.setAttribute("data-source", element.innerText);
        }
        if (element.hasAttribute("data-processed")) {
            let new_elt = document.createElement("pre");
            let graph_source = element.getAttribute("data-source");
            new_elt.appendChild(document.createTextNode(graph_source));
            new_elt.classList.add("mermaid");
            new_elt.setAttribute("data-source", graph_source);
            element.replaceWith(new_elt);
        }
    });

    let config = make_config()
    mermaid.initialize(config);
    mermaid.run();
}

init_mermaid();

let theme_observer = new MutationObserver(init_mermaid);
let body = document.getElementsByTagName("body")[0];
theme_observer.observe(body, {attributes: true});
window.theme_observer = theme_observer;
"""

import os
import re

from sphinx.ext.autosummary import generate as autosummary


def autosummary_from_docstrings(app):
    """
    Ищет .. autosummary:: в докстрингах и генерит .rst-страницы.
    """
    # Паттерн для поиска блока autosummary
    pattern = re.compile(r"^\s*\.\. autosummary::.*?(?=^\S|\Z)", re.S | re.M)

    sources = []

    # Проходим по объектам из автодока
    for name, obj in list(app.env.domains["py"].data["objects"].items()):
        doc = app.env.doc2path(obj[0], base=None)
        if not os.path.isfile(doc):
            continue
        with open(doc, encoding="utf-8") as f:
            text = f.read()
        for match in pattern.finditer(text):
            sources.append(doc)

    if sources:
        autosummary.generate_autosummary_docs(
            sources, suffix=".rst", base_path=app.srcdir, imported_members=True, app=app
        )


def setup(app):
    app.connect("builder-inited", autosummary_from_docstrings)
