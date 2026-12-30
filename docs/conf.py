# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

import os
from importlib.metadata import version as package_version
from pathlib import Path

import pypandoc

# nbsphinx looks for the Pandoc executable on PATH.
pandoc_dir = Path(pypandoc.get_pandoc_path()).parent
os.environ['PATH'] = os.pathsep.join([str(pandoc_dir), os.environ['PATH']])


# -- Project information -----------------------------------------------------

project = 'Visualization of fitness landscapes'
copyright = '2025, Carlos Martí, David McCandlish'
author = 'Carlos Martí, David McCandlish'

# The full version, including alpha/beta/rc tags
release = package_version('gpmap_tools')


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "nbsphinx",
    "sphinx.ext.autodoc",
    "numpydoc",
    "sphinxcontrib.youtube",
]

# Do NOT automatically execute notebooks when building.
nbsphinx_execute = 'never'

# API members are documented inline, without individual stub pages.
numpydoc_class_members_toctree = False

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
#
source_suffix = ['.rst', '.md']
#source_suffix = '.rst'

# The master toctree document.
master_doc = 'index'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'build', 'html', '**.ipynb_checkpoints']

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["figures"]

# These sites expect HTML requests with an identifiable client.
linkcheck_request_headers = {
    host: {
        'Accept': 'text/html,application/xhtml+xml',
        'User-Agent': 'gpmap-tools documentation link checker (https://github.com/cmarti/gpmap-tools)',
    }
    for host in ('https://www.cshl.edu', 'https://www.broadinstitute.org', 'https://genome.cshlp.org')
}
