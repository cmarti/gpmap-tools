# gpmap-tools: tools for inference and visualization of complex genotype-phenotype maps

gpmap-tools is a python library containing a suite of tools for inference and visualization of large and complex genotype-phenotype maps for genotypic spaces containing up to several million genotypes. 

gpmap-tools is written for Python 3 and is provided under an MIT open source license.
The documentation provided [here](https://gpmap-tools.readthedocs.io) is meant guide users through the basic principles underlying the method as well as explain how to use it for calculating the embedding coordinates and use the functionalities provided for advanced plotting of their own fitness landscapes. 

Please do not hesitate to contact us with any questions or suggestions for improvements.

- For technical assistance or to report bugs, please contact Carlos Martí-Gómez (<martigo@cshl.edu>)
- For more general correspondence, please contact David M. McCandlish (<mccandlish@cshl.edu>)


## Installation

### Create a new environment and activate it

The library has only been tested with specific versions of the dependent libraries, so we recommend the same to be used to avoid potential incompatibilities.

```
conda create -n gpmap python=3.8
conda activate gpmap
```

### Users: install from PyPI

```
pip install gpmap-tools
```

### Developers: from from repository

Download the repository using git and cd into it

```bash
git clone https://github.com/cmarti/gpmap-tools.git
cd gpmap_tools
pip install .
```

### Testing across Python versions

From the repository root, use [uv](https://docs.astral.sh/uv/) to install
the interpreters and tox once. Python 3.11 runs tox itself. Each test
environment uses its own interpreter and installs the built wheel.

```bash
uv python install 3.8 3.9 3.10 3.11
uv tool install --python 3.11 tox --with tox-uv
```

Tox reuses environments under `.tox/`. The first run downloads the scientific
dependencies for each Python version.

```bash
tox list                                      # Show the matrix
tox                                           # Run all versions sequentially
tox run-parallel -p 2                         # Run two versions at a time
tox run -e py311                              # Run only Python 3.11
tox run -e py311 -- test/test_matrix.py -x -vv
tox run -e py311 -- test -x --pdb             # Debug the first failure
tox run -r -e py311                           # Rebuild this environment
```

Arguments after `--` replace the default `test` path and go directly to
pytest. For interactive debugging, select `.tox/py311/bin/python` in your
editor. Rerun tox after editing the library to install the updated wheel.
Local tox runs and GitHub Actions both use `env_list` under `[tool.tox]` in
`pyproject.toml`. The separate `requires-python` field controls installation.

### Building the documentation

After installing tox as above, run these commands from the repository root.
Tox uses Python 3.11 and installs the documentation dependencies, including
Pandoc, in isolated environments.

```bash
tox -e docs             # Build HTML, reusing cached pages where possible
tox -e docs-clean       # Clear docs/_build/ and rebuild all pages
tox -e docs-live        # Rebuild and refresh the browser when you edit docs
tox -e docs-linkcheck   # Check links using the network
```

Open `docs/_build/html/index.html` after a build. For live preview, open
<http://127.0.0.1:8765> and press Ctrl+C in the terminal to stop the server.
The link checker writes its report to `docs/_build/linkcheck/output.txt`.

**Even a clean build uses saved notebook outputs.** Save the notebook with
the figures and results you want to publish. GitHub Actions runs `tox -e docs`
separately from the Python test matrix on pushes and pull requests to `dev`.
Running `tox` alone only runs the Python tests.

#### Checking notebook execution (optional)

These commands execute notebook cells and can take a long time. They check
for execution errors without writing new outputs back to the notebooks.

```bash
tox -e notebooks -- docs/usage/getting_started.ipynb  # One notebook
tox -e notebooks                                     # All examples in docs/usage
```

# References
- Martí-Gómez, C.; Zhou, J.; Chen W.; Kinney J. B.; Mccandlish, D. M. Inference and visualization of complex genotype-phenotype maps. Molecular Biology and Evolution (2026). [doi](https://academic.oup.com/mbe/article/43/2/msag023/8456298)
- Martí-Gómez, C and McCandlish, DM. Inference of fitness landscapes with heterogenous patterns of epistasis across sites (2026). [doi](https://www.biorxiv.org/content/10.64898/2026.06.25.734428v1).
- Zhou, J.; McCandlish D. M.; Minimum epistasis interpolation for sequence-function relationships. Nat. Comm. (2020) [doi](https://www.nature.com/articles/s41467-020-15512-5)
- Zhou, J.; Wong, M. S.; Chen, W.; Krainer, A. R.; Kinney J. B.; Mccandlish, D. M. Higher-Order Epistasis and Phenotypic Prediction. PNAS (2022). [doi](https://doi.org/10.1073/pnas.2204233119).
- Chen WC, Zhou J, Sheltzer JM, Kinney JB, McCandlish DM. Field theoretic density estimation for biological sequence space with applications to 5' splice site diversity and aneuploidy in cancer. PNAS (2021). [doi](https://www.pnas.org/doi/10.1073/pnas.2025782118)
- Mccandlish, D. M. Visualizing fitness landscapes. Evolution (2011). [doi](https://doi.org/10.1111/j.1558-5646.2011.01236.x)
