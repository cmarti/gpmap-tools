# Example datasets

The package downloads these files from the GitHub tag matching its release.

- `raw/` contains original experimental observations.
- `data/` contains processed observations for inference.
- `landscapes/` contains inferred genotype-phenotype maps.
- `visualizations/` contains coordinates, edges and relaxation times.

After changing data files, regenerate the checksums from the repository root
and commit the registry alongside the data.

```bash
(cd datasets && find data raw landscapes visualizations -type f ! -name 'test.*' | LC_ALL=C sort | xargs sha256sum | awk '{print $2, $1}') > gpmap/data/datasets_registry.txt
tox -e py311 -- test/test_dataset_files.py
```
