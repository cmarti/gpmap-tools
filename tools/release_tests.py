"""Offline tests of the release gates. No upload or download is performed."""

import json
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from tools import release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            chdir(self.enterContext(tempfile.TemporaryDirectory()))
        )
        release.DIST.mkdir()
        release.WHEEL.write_bytes(b"wheel")
        release.SDIST.write_bytes(b"source")
        self.run_command = self.enterContext(patch.object(release, "run"))
        self.prompt = self.enterContext(
            patch.object(release.getpass, "getpass", return_value="dummy")
        )

    def test_validation_failure_blocks_upload(self):
        with patch.object(release, "build"), patch.object(release, "check"):
            self.run_command.side_effect = subprocess.CalledProcessError(
                1, "tox"
            )
            with self.assertRaises(subprocess.CalledProcessError):
                release.validate()
        with self.assertRaises(SystemExit):
            release.publish(test=False)
        self.prompt.assert_not_called()

    def test_changed_file_blocks_both_indexes(self):
        release.RECEIPT.write_text(json.dumps(release.fingerprints()))
        release.SDIST.write_bytes(b"changed")
        for test in (True, False):
            with self.assertRaises(SystemExit):
                release.publish(test)
        self.prompt.assert_not_called()
        self.run_command.assert_not_called()

    def test_upload_only_validated_pair(self):
        (release.DIST / "old.whl").touch()
        with patch.object(release, "build"), patch.object(
            release, "check"
        ), patch("builtins.print"):
            release.validate()
        for test, server in [
            (True, "test.pypi.org"),
            (False, "upload.pypi.org"),
        ]:
            self.run_command.reset_mock()
            release.publish(test)
            args = self.run_command.call_args.args
            self.assertEqual(
                args[:-2],
                (
                    "twine",
                    "upload",
                    "--non-interactive",
                    "--repository-url",
                    f"https://{server}/legacy/",
                ),
            )
            self.assertEqual(
                [p.name for p in args[-2:]],
                [release.WHEEL.name, release.SDIST.name],
            )

    def test_verify_download_before_installation(self):
        def download(*args, **kwargs):
            self.assertIn("--no-deps", args)
            self.assertIn("https://test.pypi.org/simple/", args)
            self.assertIn(f"{release.NAME}=={release.VERSION}", args)
            target = Path(args[args.index("--dest") + 1]) / release.WHEEL.name
            target.write_bytes(b"different")

        self.run_command.side_effect = download
        with self.assertRaises(SystemExit):
            release.verify_index(test=True)
        self.run_command.assert_called_once()
