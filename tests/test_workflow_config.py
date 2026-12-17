import json
import tempfile
import unittest
from pathlib import Path

from workflow_config import (
    _resolve_path,
    filter_filenames_by_date,
    load_config,
    remove_generated_files,
    resolve_campaign_path,
)


class WorkflowConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "data"
        self.root.mkdir()
        self.campaign_dir = self.root / "ACTIVATE"
        self.campaign_dir.mkdir()
        self.config_path = Path(self.temp_dir.name) / "workflow.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_config(self, **values):
        config = {"data_root": str(self.root), "campaign": "ACTIVATE", **values}
        self.config_path.write_text(json.dumps(config), encoding="utf-8")

    def test_load_config_resolves_data_root_and_campaign_subdirectory(self):
        self.write_config()

        config = load_config(self.config_path, ("campaign",), "test")

        self.assertEqual(config["_data_root"], self.root.resolve())
        self.assertEqual(
            resolve_campaign_path(config, "AmbientDataFiles"),
            (self.campaign_dir / "AmbientDataFiles").resolve(),
        )

    def test_load_config_requires_data_root(self):
        self.write_config(data_root="")

        with self.assertRaisesRegex(ValueError, "data_root"):
            load_config(self.config_path, ("campaign",), "test")

    def test_resolve_path_maps_windows_drive_paths_to_wsl_mounts(self):
        self.assertEqual(
            _resolve_path(r"B:\ISARA_Repo\ISARA_data_files", platform="posix"),
            Path("/mnt/b/ISARA_Repo/ISARA_data_files"),
        )

    def test_filter_filenames_by_date(self):
        filenames = ["flight_20200214.nc", "flight_20200215.nc"]

        self.assertEqual(filter_filenames_by_date(filenames, ["20200214"]), [filenames[0]])
        self.assertEqual(filter_filenames_by_date(filenames, []), filenames)

    def test_remove_generated_files_is_scoped_to_matching_direct_files(self):
        output_dir = self.campaign_dir / "outputs"
        output_dir.mkdir()
        generated = output_dir / "dataset_run1.npy"
        unrelated = output_dir / "other.npy"
        nested_dir = output_dir / "dataset_subdir"
        nested_dir.mkdir()
        nested_file = nested_dir / "keep.npy"
        for path in (generated, unrelated, nested_file):
            path.write_text("test", encoding="utf-8")

        removed = remove_generated_files(
            output_dir,
            prefixes=("dataset_",),
            suffixes=(".npy",),
        )

        self.assertEqual(removed, [generated])
        self.assertFalse(generated.exists())
        self.assertTrue(unrelated.exists())
        self.assertTrue(nested_file.exists())

    def test_remove_generated_files_respects_date_filter_and_exact_names(self):
        output_dir = self.campaign_dir / "outputs"
        output_dir.mkdir()
        first_date = output_dir / "product_20200101.nc"
        second_date = output_dir / "product_20200102.nc"
        exact_output = output_dir / "collated.npy"
        for path in (first_date, second_date, exact_output):
            path.write_text("test", encoding="utf-8")

        removed = remove_generated_files(
            output_dir,
            prefixes=("product_",),
            suffixes=(".nc",),
            include_tokens=("20200102",),
            exact_names=("collated.npy",),
        )

        self.assertEqual(set(removed), {second_date, exact_output})
        self.assertTrue(first_date.exists())

    def test_remove_generated_files_requires_explicit_target(self):
        with self.assertRaisesRegex(ValueError, "filename or prefix"):
            remove_generated_files(self.campaign_dir)

    def test_remove_generated_files_can_preserve_collated_input(self):
        output_dir = self.campaign_dir / "outputs"
        output_dir.mkdir()
        retrieval = output_dir / "activate-mrg-flight_20200101.npy"
        collated = output_dir / "activate-mrg-flight_DataRetrievals.npy"
        retrieval.write_text("test", encoding="utf-8")
        collated.write_text("test", encoding="utf-8")

        remove_generated_files(
            output_dir,
            prefixes=("activate-mrg-flight_",),
            suffixes=(".npy",),
            exclude_suffixes=("_DataRetrievals.npy",),
        )

        self.assertFalse(retrieval.exists())
        self.assertTrue(collated.exists())


if __name__ == "__main__":
    unittest.main()
