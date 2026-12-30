#!/usr/bin/env python
import os
import unittest
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pooch

from gpmap import datasets
from gpmap.datasets import DataSet, download_datasets, list_available_datasets
from gpmap.inference import SeqDEFT, VCregression

DATA = Path(__file__).resolve().parents[1] / "datasets"


class DatasetsTests(unittest.TestCase):
    def setUp(self):
        user_data = TemporaryDirectory()
        self.addCleanup(user_data.cleanup)
        env = patch.dict(os.environ, GPMAP_USER_DATA_DIR=user_data.name)
        env.start()
        self.addCleanup(env.stop)

    def test_checkout_uses_local_files(self):
        with patch.dict(os.environ):
            os.environ.pop("GPMAP_DATA_DIR", None)
            with patch.object(datasets._REGISTRY, "fetch") as fetch:
                self.assertGreater(len(DataSet("serine").data), 0)
                fetch.assert_not_called()

    def test_dataset_class(self):
        # Test dimensions on GB1 dataset
        dataset = DataSet("gb1")

        data = dataset.data
        assert data.shape[0] < 20**4

        landscape = dataset.landscape
        assert landscape.shape[0] == 20**4

        # Test that all datasets in global variable are available
        for dataset_name in list_available_datasets():
            dataset = DataSet(dataset_name)

        # Test error with missing dataset
        try:
            dataset = DataSet("gb2")
            self.fail()
        except ValueError:
            pass

    def test_raw_data(self):
        dataset = DataSet("gb1")
        assert dataset.raw_data.shape[0] < dataset.landscape.shape[0]
        assert np.all(dataset.raw_data.columns == ["input", "selected"])

        dataset = DataSet("pard")
        assert dataset.raw_data.shape[0] <= dataset.landscape.shape[0]
        assert dataset.raw_data.shape[1] == 8

        # Test error with missing raw data
        try:
            dataset = DataSet("serine")
            dataset.raw_data
            self.fail()
        except ValueError:
            pass

    def test_build_regression_dataset(self):
        np.random.seed(0)
        lambdas = np.array([10, 2, 0.5, 0.1, 0.02, 0])
        model = VCregression(seq_length=5, alphabet_type="dna", lambdas=lambdas)
        _, X, y, y_var = model.simulate(y_var=0.01, p_missing=0.2)
        data = pd.DataFrame({"y": y, "y_var": y_var}, index=X)

        # Build dataset
        test = DataSet("test", data=data)
        test.build()

        # Load newly built dataset
        test = DataSet("test")
        assert test.landscape.shape[0] == 4**5
        assert test.nodes.shape[0] == 4**5

    def test_build_probability_dataset(self):
        np.random.seed(0)
        model = SeqDEFT(P=2, a=500, seq_length=5, alphabet_type="dna")
        _, X = model.simulate(N=1000)
        data = pd.DataFrame({"X": X})

        # Build dataset
        test = DataSet("test", data=data)
        test.build()

        # Load newly built dataset
        test = DataSet("test")
        assert test.landscape.shape[0] == 4**5
        assert test.nodes.shape[0] == 4**5

    def test_visualization(self):
        serine = DataSet("serine")
        assert serine.nodes.shape[0] == serine.data.shape[0]
        assert serine.edges.shape[0] > serine.data.shape[0]
        assert serine.relaxation_times.shape[0] == 19

    def test_build_dataset(self):
        dataset = DataSet("serine")


class DatasetFilesTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.tmp_path = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.dict(os.environ))
        os.environ.pop("GPMAP_DATA_DIR", None)
        # Simulate an installed package outside a checkout for download tests.
        stack.enter_context(patch("gpmap.settings.CHECKOUT_DATA_DIR", None))
        os.environ["GPMAP_USER_DATA_DIR"] = str(self.tmp_path / "user")
        self.cache = self.tmp_path / "cache"
        stack.enter_context(
            patch.object(datasets._REGISTRY, "path", self.cache)
        )
        self.downloads = []
        self.downloader = stack.enter_context(
            patch.object(
                pooch.HTTPDownloader, "__call__", side_effect=self._download
            )
        )

    def _download(self, url, output_file, pooch):
        base = (
            "https://raw.githubusercontent.com/cmarti/gpmap-tools/"
            f"{version('gpmap-tools')}/datasets/"
        )
        self.assertTrue(url.startswith(base), url)
        key = url[len(base) :]
        self.downloads.append(key)
        copyfile(DATA / key, output_file)

    def test_registry_matches_checkout(self):
        files = {
            path.relative_to(DATA).as_posix(): pooch.file_hash(str(path))
            for path in DATA.glob("*/*")
            if path.suffix in {".pq", ".npz", ".csv"}
            and not path.name.startswith("test.")
        }
        self.assertDictEqual(files, datasets._REGISTRY.registry)

    def test_lazy_download_and_reuse(self):
        self.assertIn("serine", list_available_datasets())
        dataset = DataSet("serine")
        self.downloader.assert_not_called()
        first = dataset.data
        self.assertIs(dataset.data, first)
        pd.testing.assert_frame_equal(DataSet("serine").data, first)
        self.assertEqual(self.downloads, ["data/serine.pq"])
        self.assertGreater(len(dataset.edges), 0)
        self.assertEqual(self.downloads[-1], "visualizations/serine.edges.npz")

    def test_missing_components_and_bad_names_do_not_download(self):
        with self.assertRaises(ValueError):
            DataSet("serine").raw_data
        with self.assertRaises(ValueError):
            download_datasets(["serine", "unknown"])
        with self.assertRaises(ValueError):
            DataSet("../outside", data=pd.DataFrame())
        self.downloader.assert_not_called()

    def test_prefetch(self):
        paths = download_datasets("intron.30C")
        self.assertTrue(paths)
        for path in paths:
            self.assertTrue(Path(path).is_file())
            self.assertTrue(Path(path).name.startswith("intron.30C."))
        download_datasets(["intron.30C", "serine"])
        self.assertIn("data/serine.pq", self.downloads)
        self.assertEqual(self.downloads.count("data/intron.30C.pq"), 1)
        self.assertEqual(download_datasets([]), [])

    def test_all_files_from_offline_directory(self):
        os.environ["GPMAP_DATA_DIR"] = str(DATA)
        paths = download_datasets()
        self.assertEqual(len(paths), len(datasets._REGISTRY.registry))
        self.assertGreater(len(DataSet("serine").nodes), 0)
        missing = self.tmp_path / "missing"
        os.environ["GPMAP_DATA_DIR"] = str(missing)
        with self.assertRaisesRegex(FileNotFoundError, "GPMAP_DATA_DIR"):
            DataSet("serine").data
        self.downloader.assert_not_called()
        self.assertFalse(missing.exists())

    def test_corrupt_cache_is_replaced(self):
        path = self.cache / "data/serine.pq"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"bad data")
        self.assertGreater(len(DataSet("serine").data), 0)
        self.assertEqual(self.downloads, ["data/serine.pq"])
        self.assertEqual(
            path.read_bytes(), (DATA / "data/serine.pq").read_bytes()
        )

    def test_bad_download_is_not_cached(self):
        def corrupt(url, output_file, pooch):
            Path(output_file).write_bytes(b"not the expected file")

        self.downloader.side_effect = corrupt
        with self.assertRaisesRegex(ValueError, "hash"):
            DataSet("serine").data
        self.assertFalse((self.cache / "data/serine.pq").exists())

    def test_user_storage_and_export(self):
        data = pd.DataFrame({"y": [1.0, 2.0]}, index=["A", "B"])
        dataset = DataSet("example", data=data)
        dataset.save()
        self.assertIn("example", list_available_datasets())
        pd.testing.assert_frame_equal(DataSet("example").data, data)
        with self.assertRaises(ValueError):
            DataSet("example").landscape
        dataset.save(self.tmp_path / "export")
        self.assertTrue((self.tmp_path / "export/example.data.pq").is_file())
        dataset.rename("serine")
        with self.assertRaisesRegex(ValueError, "Rename"):
            dataset.save()
        self.downloader.assert_not_called()
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    import sys

    sys.argv = ["", "DatasetsTests", "DatasetFilesTests"]
    unittest.main()
