import json
import tempfile
import unittest
from pathlib import Path

from workflow_config import (
    _resolve_path,
    filter_filenames_by_date,
    load_config,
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


if __name__ == "__main__":
    unittest.main()
