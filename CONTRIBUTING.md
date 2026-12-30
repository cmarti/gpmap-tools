# Development

## Setup

From the repository root, install the interpreters and tox with [uv](https://docs.astral.sh/uv/).

```bash
uv python install 3.8 3.9 3.10 3.11
uv tool install --python 3.11 tox --with tox-uv
```

For interactive development, optionally install an editable copy.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

## Testing

```bash
tox                                      # All Python versions
tox run-parallel -p 2                    # Two versions at a time
tox -e py311                             # Python 3.11
tox -e py311 -- test/test_matrix.py      # One module
tox -e py311 -- test -x --pdb            # Debug the first failure
tox -r -e py311                          # Recreate the environment
```

Tox installs a fresh wheel in each selected environment under `.tox/`.
Arguments after `--` replace the default `test` path. Local tests and GitHub
Actions share `[tool.tox].env_list` in `pyproject.toml`.

Tox reads example data directly from [datasets/](datasets/README.md). For
interactive use from a checkout, run `export GPMAP_DATA_DIR="$PWD/datasets"`.

## Documentation

```bash
tox -e docs             # Incremental HTML build
tox -e docs-clean       # Clear docs/_build/ and rebuild
tox -e docs-live        # Live preview, Ctrl+C to stop
tox -e docs-linkcheck   # Check external links
```

Open `docs/_build/html/index.html` or visit <http://127.0.0.1:8765> during
live preview. Link reports go to `docs/_build/linkcheck/output.txt`.

All builds use saved notebook outputs. Run cells explicitly to check for
errors without overwriting notebooks. This can take a while.

```bash
tox -e notebooks -- docs/usage/getting_started.ipynb
tox -e notebooks        # All notebooks
```

See [RELEASE.md](RELEASE.md) for publishing.
