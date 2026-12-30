# Example datasets

Installed packages download these files from the GitHub tag set by
`DATASET_TAG` in [gpmap/datasets.py](../gpmap/datasets.py). Reuse the tag
across package releases until the data changes.

- `raw/` contains original experimental observations.
- `data/` contains processed observations for inference.
- `landscapes/` contains inferred genotype-phenotype maps.
- `visualizations/` contains coordinates, edges and relaxation times.

When data changes, set `DATASET_TAG` to the next unused tag (e.g. `datasets-v2`)
and regenerate the checksums from the repository root.

```bash
(cd datasets && find data raw landscapes visualizations -type f ! -name 'test.*' | LC_ALL=C sort | xargs sha256sum | awk '{print $2, $1}') > gpmap/data/datasets_registry.txt
tox -e py311 -- test/test_datasets.py
```

Commit the data, registry and tag setting together. Tag that commit and push
the new tag before testing on TestPyPI. Leave existing tags in place.

```bash
git tag -a datasets-v2 -m "Example datasets v2"
git push github refs/tags/datasets-v2
```
