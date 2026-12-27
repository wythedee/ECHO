"""Synthetic preprocessing checks. No model or source EEG required."""

import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from dataset_metadata import DATASET_BASIC_TASKS
from EEG_Dataset.share import pipeline, template_ch_names
from EEG_Montage.AdaptiveGrouping import AdaptiveGrouping
from preprocess import convert, module_name, validate


class TestPreprocessing(unittest.TestCase):
    def test_registry(self):
        mapper = AdaptiveGrouping("ch75")
        self.assertEqual(template_ch_names, mapper.template_channels)
        for key, info in DATASET_BASIC_TASKS.items():
            if key == "MI_Default":
                continue
            with self.subTest(dataset=key):
                module = import_module("EEG_Dataset." + module_name(info.h5_name))
                meta = getattr(module, key)
                self.assertEqual(meta.h5_name, info.h5_name)
                self.assertEqual(meta.classes, info.classes)
                for ch in meta.ch_names:
                    self.assertIn(ch.lower(), mapper.lookup_template_ch_by_src.keys())

    def test_mapping(self):
        x = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
        clipped = np.clip(x, *np.percentile(x, [0.1, 99.9]))
        q1, median, q3 = np.percentile(clipped, [25, 50, 75])
        z = (clipped - median) / (q3 - q1)
        mapped = pipeline(x, ["T7", "T3", "Cz"])
        self.assertEqual(mapped.shape, (2, 75, 3))
        np.testing.assert_allclose(
            mapped[:, template_ch_names.index("T3")], (z[:, 0] + z[:, 1]) / 3, atol=1e-6
        )
        np.testing.assert_allclose(mapped[:, template_ch_names.index("Cz")], z[:, 2] / 2, atol=1e-6)
        self.assertFalse(mapped[:, 0].any())
        with self.assertRaises(ValueError):
            pipeline(np.zeros_like(x), ["T7", "T3", "Cz"])

    def test_bci_sessions(self):
        from unittest.mock import patch

        import mne
        from scipy.io import savemat

        from EEG_Dataset import MI_04_BCI_IV_2a as bci

        rng = np.random.default_rng(7)
        channels = bci.CH_NAMES + ["EOG-left", "EOG-central", "EOG-right"]

        def recording(path):
            raw = mne.io.RawArray(
                rng.normal(scale=1e-6, size=(25, 3000)), mne.create_info(channels, 250, "eeg"), verbose=False
            )
            codes = ["769", "770"] if path.endswith("T.gdf") else ["783", "783"]
            raw.set_annotations(mne.Annotations([1, 6], [0, 0], codes))
            return raw

        with (
            TemporaryDirectory() as root,
            patch.object(bci, "SRC_FOLDER", root),
            patch.object(mne.io, "read_raw_gdf", side_effect=recording),
        ):
            labels = Path(root) / bci.SRC_NAME / "true_labels"
            labels.mkdir(parents=True)
            for session, ids in [("T", [1, 2]), ("E", [3, 4])]:
                savemat(labels / f"A01{session}.mat", {"classlabel": ids})
            _, x, y = bci.proc_one("A01")
            self.assertEqual(x.shape, (4, 75, 1000))
            np.testing.assert_array_equal(y, [0, 1, 2, 3])

    def test_sleep(self):
        from scipy.io import savemat

        rng = np.random.default_rng(6)
        with TemporaryDirectory() as root:
            base = Path(root) / "raw" / "SLEEP" / "SLEEP_05_isruc"
            out = Path(root) / "prepared"
            for group, extra in [("S1", 30), ("S3", 0)]:
                folder = base / (group + "_Data")
                (folder / "mat").mkdir(parents=True)
                (folder / "1/1").mkdir(parents=True)
                (folder / "1/1/1_1.txt").write_text("0\n5\n" + "0\n" * extra)
                savemat(
                    folder / "mat/1.mat",
                    {
                        ch: rng.normal(size=(2, 6000))
                        for ch in ["F3_A2", "C3_A2", "O1_A2", "F4_A1", "C4_A1", "O2_A1"]
                    },
                )
                name = "SLEEP_05_isruc_" + group
                convert(name, Path(root) / "raw", out, 1)
                with h5py.File(out / "SLEEP" / (name + ".h5")) as f:
                    self.assertEqual(f["1/X"].shape, (2, 75, 7500))
                    np.testing.assert_array_equal(f["1/Y"][:], [0, 4])

    def test_deap(self):
        import pickle
        from unittest.mock import patch

        from EEG_Dataset import EMO_01_DEAP as deap

        with TemporaryDirectory() as root, patch.object(deap, "SRC_FOLDER", root):
            folder = Path(root) / deap.NAME
            folder.mkdir()
            with (folder / "s01.dat").open("wb") as fp:
                pickle.dump(
                    {
                        "data": np.random.default_rng(4).normal(size=(2, 32, 128 * 23)),
                        "labels": np.array([[5], [6]]),
                    },
                    fp,
                )
            _, x, y = deap.proc_one("s01")
            self.assertEqual(x.shape, (4, 75, 2500))
            np.testing.assert_array_equal(y, [0, 0, 1, 1])

    def test_decoder_classes(self):
        import ast

        path = Path(__file__).resolve().parents[1] / "EEG2Text/EEG_dataset_config.py"
        lookup = {info.h5_name: info.classes for info in DATASET_BASIC_TASKS.values()}
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Dict):
                values = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
                if "classes" in values:
                    name = values["name"].value
                    self.assertEqual(ast.literal_eval(values["classes"]), lookup[name])
                    self.assertEqual(values["n_classes"].value, len(lookup[name]))

    def test_conversion(self):
        from EEG_Dataset import MI_05_Weibo2014 as dataset

        rng = np.random.default_rng(10)
        with TemporaryDirectory() as root:
            raw, out = Path(root) / "raw", Path(root) / "prepared"
            folder = raw / "MI" / dataset.SRC_NAME
            folder.mkdir(parents=True)
            for subject in dataset.SUBJECTS:
                np.savez(
                    folder / (subject + ".npz"),
                    fs=250,
                    x_data=rng.normal(size=(3, len(dataset.CH_NAMES), 1000)),
                    y_data=[1, 2, 3],
                )
            convert(dataset.NAME, raw, out, 1)
            path = out / "MI" / (dataset.NAME + ".h5")
            with h5py.File(path, "r+") as f:
                self.assertEqual(set(f), set(dataset.SUBJECTS))
                self.assertEqual(f["s1/X"].shape, (2, 75, 1000))
                np.testing.assert_array_equal(f["s1/Y"][:], [0, 1])
                f["s1/Y"][0] = 255
            with self.assertRaises(ValueError):
                validate(path, dataset.NAME)
            with self.assertRaises(FileExistsError):
                convert(dataset.NAME, raw, out, 1)


if __name__ == "__main__":
    unittest.main()
