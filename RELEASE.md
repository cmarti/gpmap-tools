# Releasing gpmap-tools

## 1. Prepare the release

Follow the [setup instructions](CONTRIBUTING.md#setup) once. Replace `X.Y.Z`
with the new version and choose `patch`, `minor` or `major`.

```bash
git switch -c release-X.Y.Z dev
uv version --bump patch --frozen
uv version --short
```

Update [CHANGELOG.md](CHANGELOG.md) and, if the examples changed, the
[dataset registry](datasets/README.md). Add new files and commit the changes.

## 2. Validate locally

```bash
tox -e release-check
```

This builds and checks both distributions, tests the wheel on all supported
versions and the source archive on 3.11, and builds docs using saved outputs.
To debug individual stages, use `tox -e build`, `tox -e check-dist` or `tox -e test-dist`.

Keep the validated files and checksum record in `dist/` for both uploads.
Rebuilding invalidates the record.

## 3. Rehearse on TestPyPI

Use separate API tokens for each index. Enter them at the prompts.

```bash
tox -e publish-test
tox -e test-testpypi
```

## 4. Merge and tag

```bash
git switch master
git merge --no-ff release-X.Y.Z
git tag -a X.Y.Z -m "Release X.Y.Z"
git switch dev
git merge --no-ff release-X.Y.Z
git switch master
```

## 5. Publish to PyPI

Confirm the tagged contents match the validated release. Push the exact
version tag (without a `v` prefix) before publishing so dataset downloads work.

```bash
git push github X.Y.Z
```

```bash
tox -e publish
tox -e test-pypi
```

Both verification commands compare the downloaded wheel with the local copy
and run tests on Python 3.11. Check the [project page](https://pypi.org/project/gpmap-tools/)
and push the reviewed branches.
