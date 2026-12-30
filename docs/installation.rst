.. _installation:

Installation
============

We recommend using an new independent environment with python3.8, as used during 
development and testing of gpmap-tools to minimize problems with dependencies. For instance,
one can create and activate a new conda environment as follows: ::

    $ conda create -n gpmap python=3.8
    $ conda activate gpmap

gpmap-tools is available in PyPI and installable through ``pip`` package manager: ::

    $ pip install gpmap-tools

You can also install the latest or specific versions from `GitHub <https://github.com/cmarti/gpmap-tools>`_ as follows: ::

    $ git clone https://github.com/cmarti/gpmap-tools.git

and install it in the current python environment: ::
    
    $ cd gpmap-tools
    $ pip install .

For developers, tests can be run with using ``pytest``: ::

    $ pytest test


Example datasets
----------------

The first access to a dataset component downloads it from GitHub and checks
its SHA-256 checksum. Later sessions reuse the local cache. For example,
reading the observations does not download the landscape or visualization.

.. code-block:: python

    from gpmap.datasets import DataSet, download_datasets, list_available_datasets

    list_available_datasets()        # No download
    gb1 = DataSet("gb1")
    observations = gb1.data          # Only the processed data

Before working offline, download the examples you need.

.. code-block:: python

    download_datasets("gb1")
    download_datasets(["gb1", "serine"])
    download_datasets()              # All examples

When using an editable installation or running Python from within a checkout,
gpmap-tools automatically reads the repository's ``datasets`` directory.
Set ``GPMAP_DATA_DIR`` before starting Python to use a different local copy.
Missing local files raise an error without contacting GitHub.

By default, ``DataSet.save()`` stores your own datasets in the platform's
user data directory, separate from the download cache. Set
``GPMAP_USER_DATA_DIR`` to choose another location. Use ``save(fdir=...)``
to export files to a specific directory.
