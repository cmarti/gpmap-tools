"""Local release commands invoked by the opt-in tox environments."""

import configparser
import getpass
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

import tomllib
from packaging.utils import canonicalize_name
from packaging.version import Version

CONFIG = tomllib.loads(Path("pyproject.toml").read_text())
PROJECT = CONFIG["project"]
NAME = canonicalize_name(PROJECT["name"])
VERSION = str(Version(PROJECT["version"]))
STEM = f"{NAME.replace('-', '_')}-{VERSION}"
DIST = Path("dist")
WHEEL = DIST / f"{STEM}-py3-none-any.whl"
SDIST = DIST / f"{STEM}.tar.gz"
RECEIPT = DIST / f".{STEM}.validated.json"
MATRIX = ",".join(CONFIG["tool"]["tox"]["env_list"])


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprints():
    return {path.name: digest(path) for path in (WHEEL, SDIST)}


def build():
    # Stage tracked inputs from the working tree, excluding local build caches.
    DIST.mkdir(exist_ok=True)
    RECEIPT.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as tmp:
        source = Path(tmp) / "source"
        files = (
            subprocess.check_output(["git", "ls-files", "-z"])
            .decode()
            .split("\0")
        )
        for name in filter(None, files):
            if name.startswith("datasets/"):
                continue
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, target)
        output = Path(tmp) / "dist"
        run(
            sys.executable,
            "-m",
            "build",
            "--installer",
            "uv",
            "--outdir",
            output,
            source,
        )
        for artifact in (SDIST, WHEEL):
            (output / artifact.name).replace(artifact)


def check():
    run("twine", "check", "--strict", WHEEL, SDIST)
    for path in (WHEEL, SDIST):
        size = path.stat().st_size / 2**20
        print(f"{path}: {size:.1f} MiB", flush=True)
        if size > 100:
            print(
                "WARNING: exceeds the default PyPI file limit. Check your project quota."
            )

    setuptools = CONFIG["tool"]["setuptools"]
    expected = {
        p.as_posix()
        for package in setuptools["packages"]
        for p in Path(*package.split(".")).glob("*.py")
    }
    for pattern in setuptools["package-data"]["gpmap"]:
        expected.update(
            p.as_posix()
            for p in Path("gpmap").glob(pattern)
            if p.is_file() and not p.name.startswith("test.")
        )

    with zipfile.ZipFile(WHEEL) as wheel, tarfile.open(SDIST) as source:
        for metadata in (
            wheel.read(f"{STEM}.dist-info/METADATA"),
            source.extractfile(f"{STEM}/PKG-INFO").read(),
        ):
            info = BytesParser().parsebytes(metadata, headersonly=True)
            if (
                canonicalize_name(info["Name"]) != NAME
                or info["Version"] != VERSION
            ):
                raise SystemExit(
                    "Distribution metadata differs from pyproject.toml"
                )
        for archive, names in [
            (WHEEL, set(wheel.namelist())),
            (SDIST, {n.removeprefix(STEM + "/") for n in source.getnames()}),
        ]:
            missing = expected - names
            if missing:
                raise SystemExit(f"{archive} missing {sorted(missing)}")
            if any(n.startswith(("gpmap/datasets/", "datasets/")) for n in names):
                raise SystemExit(f"{archive} contains external dataset files")
        entries = configparser.ConfigParser()
        entries.optionxform = str
        entries.read_string(
            wheel.read(f"{STEM}.dist-info/entry_points.txt").decode()
        )
        if dict(entries["console_scripts"]) != PROJECT["scripts"]:
            raise SystemExit("Wheel entry points differ from pyproject.toml")


def test_artifact(path, environments):
    run(
        "tox",
        "run-parallel",
        "-p",
        "2",
        "-e",
        environments,
        "--workdir",
        ".tox/release-tests",
        "--recreate",
        "--installpkg",
        path.resolve(),
    )


def validate():
    build()
    original = fingerprints()
    check()
    run("tox", "run", "-e", "docs-clean", "--installpkg", WHEEL.resolve())
    test_dist()
    if fingerprints() != original:
        raise SystemExit("Artifacts changed during validation")
    RECEIPT.write_text(json.dumps(original, indent=2) + "\n")
    print(f"Validated {NAME} {VERSION}. No files uploaded.")


def test_dist():
    failed = []
    for path, environments in [(WHEEL, MATRIX), (SDIST, "py311")]:
        try:
            test_artifact(path, environments)
        except subprocess.CalledProcessError:
            failed.append(path.name)
    if failed:
        raise SystemExit(f"Release tests failed for {', '.join(failed)}")


def publish(test):
    if not RECEIPT.is_file():
        raise SystemExit(
            "Run tox -e release-check successfully before publishing."
        )
    validated = json.loads(RECEIPT.read_text())
    server = "test.pypi.org" if test else "upload.pypi.org"
    # A concurrent rebuild must not replace either file during an upload.
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(shutil.copy(path, tmp)) for path in (WHEEL, SDIST)]
        if validated != {path.name: digest(path) for path in files}:
            raise SystemExit("Artifacts changed. Rerun tox -e release-check.")
        token = getpass.getpass(f"API token for {server} ({NAME} {VERSION}): ")
        if not token:
            raise SystemExit("No token supplied")
        run(
            "twine",
            "upload",
            "--non-interactive",
            "--repository-url",
            f"https://{server}/legacy/",
            *files,
            env={
                **os.environ,
                "TWINE_USERNAME": "__token__",
                "TWINE_PASSWORD": token,
            },
        )


def verify_index(test):
    server = "test.pypi.org" if test else "pypi.org"
    with tempfile.TemporaryDirectory() as tmp:
        # Resolve only this wheel on the selected index. Tox installs dependencies separately.
        run(
            sys.executable,
            "-m",
            "pip",
            "--isolated",
            "download",
            "--no-cache-dir",
            "--no-deps",
            "--only-binary=:all:",
            "--index-url",
            f"https://{server}/simple/",
            "--dest",
            tmp,
            f"{NAME}=={VERSION}",
            env={**os.environ, "PIP_CONFIG_FILE": os.devnull},
        )
        downloaded = Path(tmp) / WHEEL.name
        if digest(downloaded) != digest(WHEEL):
            raise SystemExit(f"Wheel on {server} differs from {WHEEL}")
        test_artifact(downloaded, "py311")


if __name__ == "__main__":
    actions = {
        "build": build,
        "check-dist": check,
        "test-dist": test_dist,
        "release-check": validate,
        "publish-test": lambda: publish(test=True),
        "publish": lambda: publish(test=False),
        "test-testpypi": lambda: verify_index(test=True),
        "test-pypi": lambda: verify_index(test=False),
    }
    actions[sys.argv[1]]()
